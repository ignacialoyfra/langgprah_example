# orchestrator.py
# -*- coding: utf-8 -*-
import os, json, asyncio, datetime, re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from jsonschema import validate, ValidationError

# OpenAI LLM
from langchain_openai import ChatOpenAI

# MCP cliente (stdio) + adaptadores LangChain
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools

# LangGraph (ReAct)
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

# RAGAS
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness
from datasets import Dataset
from langchain_openai import ChatOpenAI as LCChatOpenAI

from langchain_core.tools import tool

# ============================
# Config de timeouts (segundos)
# ============================
TIMEOUT_PLANNER         = 30
TIMEOUT_EXECUTOR        = 45
TIMEOUT_MCP_TOOL        = 20
TIMEOUT_RAGAS_IN_TOOL   = 55   # timeout interno para RAGAS dentro de la tool

# ============================
# Utilidades
# ============================
def ts():
    return datetime.datetime.now().strftime("%H:%M:%S")

def log(msg: str):
    print(f"⏱️ [{ts()}] {msg}", flush=True)

def _get_attr(obj: Any, *names: str, default: Optional[Any] = None) -> Any:
    """Obtiene atributo o clave dict tolerando camelCase/snake_case."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
        if isinstance(obj, dict) and n in obj:
            return obj[n]
    return default

def pretty_schema(sch: Dict[str, Any]) -> str:
    return json.dumps(sch or {"type": "object"}, ensure_ascii=False, indent=2)

def extract_json(payload: str):
    """
    Extrae el primer objeto o arreglo JSON del string.
    Soporta respuestas con texto extra o bloques ```json ... ```.
    """
    if not isinstance(payload, str):
        return payload
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", payload, flags=re.IGNORECASE)
    if m:
        payload = m.group(1).strip()
    # Objeto
    try:
        start = payload.index("{"); end = payload.rindex("}") + 1
        return json.loads(payload[start:end])
    except Exception:
        pass
    # Array
    try:
        start = payload.index("["); end = payload.rindex("]") + 1
        return json.loads(payload[start:end])
    except Exception:
        pass
    # Último intento
    return json.loads(payload)

def coerce_value(value: Any, schema_type: Any):
    """Convierte valores string a tipos esperados por el schema ('integer','number','string','boolean')."""
    if isinstance(schema_type, list):
        schema_type = [t for t in schema_type if t != "null"][0] if schema_type else None
    if schema_type == "integer":
        if isinstance(value, int): return value
        try: return int(value)
        except Exception: return value
    if schema_type == "number":
        if isinstance(value, (int, float)): return value
        try: return float(value)
        except Exception: return value
    if schema_type == "boolean":
        if isinstance(value, bool): return value
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("true","1","yes","y","si","sí"): return True
            if v in ("false","0","no","n"): return False
        return value
    if schema_type == "string":
        return str(value)
    return value

def filter_and_coerce_args(raw_args: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    """Filtra a solo propiedades válidas y hace coerción de tipos según JSON Schema."""
    if not isinstance(raw_args, dict):
        return {}
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    out = {}
    for k, v in raw_args.items():
        if k in props:
            stype = props[k].get("type")
            out[k] = coerce_value(v, stype)
    required = schema.get("required", []) if isinstance(schema, dict) else []
    for k in required:
        if k not in out and k in raw_args:
            out[k] = raw_args[k]
    return out

def normalize_plan_item(step: Any) -> Dict[str, Any]:
    """Convierte múltiples formatos de step a {'tool': str, 'args': dict} si es posible."""
    if isinstance(step, str):
        return {"tool": step, "args": {}}
    if not isinstance(step, dict):
        raise ValueError("Cada paso debe ser objeto o string.")
    if "tool" in step:
        return {"tool": step["tool"], "args": step.get("args", {})}
    if "action" in step:
        return {"tool": step["action"], "args": step.get("input", step.get("args", {}))}
    if "name" in step:
        return {"tool": step["name"], "args": step.get("args", step.get("input", {}))}
    if "tool_name" in step:
        return {"tool": step["tool_name"], "args": step.get("parameters", step.get("args", {}))}
    # dict de un solo par { "<tool>": {args...} }
    if len(step) == 1:
        tname, targs = list(step.items())[0]
        if isinstance(tname, str) and isinstance(targs, (dict, list)):
            return {"tool": tname, "args": targs if isinstance(targs, dict) else {}}
    raise ValueError("Paso sin 'tool' ni formato reconocible.")

# ============================
# Estado del grafo
# ============================
@dataclass
class OrchestrationState:
    user_input: Dict[str, Any]
    plan: List[Dict[str, Any]] = field(default_factory=list)
    tries: int = 0
    eval_score: Dict[str, float] = field(default_factory=dict)
    eval_ok: bool = False
    critique: str = ""
    execution_outputs: List[Any] = field(default_factory=list)
    final_answer: Any = None

# ============================
# Config LLM
# ============================
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)

# ============================
# Tools asíncronas
# ============================
@tool(
    "ragas_evaluate",
    description=(
        "Evalúa un plan vs una tarea con RAGAS (answer_relevancy y faithfulness). "
        "Recibe: task (str), plan_json (str), tool_contexts_json (str). "
        "Retorna JSON con 'scores', 'ok', 'critique'."
    ),
    return_direct=True
)
async def ragas_evaluate_tool(task: str, plan_json: str, tool_contexts_json: str,
                              thresholds_json: str = None) -> str:
    # Umbrales permisivos (override por ENV o thresholds_json)
    try:
        base = {
            "answer_relevancy": float(os.getenv("RAGAS_MIN_RELEVANCY", "0.55")),
            "faithfulness": float(os.getenv("RAGAS_MIN_FAITHFULNESS", "0.0")),
        }
        if thresholds_json:
            base.update(json.loads(thresholds_json))
    except Exception:
        base = {"answer_relevancy": 0.55, "faithfulness": 0.0}

    log(f"RAGAS ⚙️ umbrales -> relevancy>={base['answer_relevancy']:.2f} | faithfulness>={base['faithfulness']:.2f}")
    log("RAGAS ▶️ inicio evaluación")

    try:
        plan = json.loads(plan_json)
        contexts = json.loads(tool_contexts_json)
    except Exception as e:
        log(f"RAGAS ❌ bad_inputs: {e}")
        return json.dumps({"error": f"bad_inputs: {str(e)}"})

    answer_text = "Plan:\n" + "\n".join(
        [f"- step {i+1}: {p.get('tool')} args={json.dumps(p.get('args', {}), ensure_ascii=False)}"
         for i, p in enumerate(plan)]
    )
    ds = Dataset.from_dict({
        "question": [task],
        "answer": [answer_text],
        "contexts": [contexts],
    })

    judge_llm = LCChatOpenAI(model=OPENAI_MODEL, temperature=0)

    def _run_ragas():
        return evaluate(ds, metrics=[answer_relevancy, faithfulness], llm=judge_llm).to_pandas()

    try:
        df = await asyncio.wait_for(asyncio.to_thread(_run_ragas), timeout=TIMEOUT_RAGAS_IN_TOOL)
        a_rel = float(df["answer_relevancy"][0])
        faith = float(df["faithfulness"][0])
        log(f"RAGAS ✅ scores: answer_relevancy={a_rel:.3f} | faithfulness={faith:.3f}")
    except asyncio.TimeoutError:
        log("RAGAS ⏳ timeout interno")
        return json.dumps({"error": "ragas_timeout"})
    except Exception as e:
        log(f"RAGAS ❌ fallo: {e}")
        return json.dumps({"error": f"ragas_failed: {str(e)}"})

    ok = (a_rel >= base["answer_relevancy"]) and (faith >= base["faithfulness"])

    critique = []
    if a_rel < base["answer_relevancy"]:
        critique.append(f"Mejorar relevancia (score={a_rel:.2f} < {base['answer_relevancy']:.2f}).")
    if faith < base["faithfulness"]:
        critique.append(f"Mejorar consistencia (score={faith:.2f} < {base['faithfulness']:.2f}).")
    critique = " ".join(critique) or "Plan suficiente según umbrales permisivos."

    return json.dumps({
        "scores": {"answer_relevancy": a_rel, "faithfulness": faith},
        "ok": ok,
        "critique": critique
    }, ensure_ascii=False)

# ============================
# Prompts de los agentes
# ============================
PLANNER_SYS = (
    "Eres un PLANIFICADOR.\n"
    "- Puedes llamar SOLO a mcp_list_tools y mcp_get_schema para informarte.\n"
    "- NO devuelvas la lista de herramientas ni descripciones.\n"
    "- Devuelve EXCLUSIVAMENTE un JSON con 'plan' = lista de pasos. Cada paso:\n"
    "  {\"tool\":\"<nombre_exacto_de_tool>\", \"args\":{ propiedades válidas según el JSON Schema }}\n"
    "- Ajusta los args a los schemas y usa los campos de la entrada del usuario.\n"
    "- No ejecutes herramientas: SOLO planifica.\n"
)

EXECUTOR_SYS = (
    "Eres un EJECUTOR. Recibirás un plan JSON (lista de pasos). Para cada paso, llama 'run_step' "
    "con step_index, tool_name y args_json EXACTOS. Devuelve SOLO JSON: {\"outputs\":[...], \"final\": ...}"
)

# ============================
# Orquestación principal (async)
# ============================
async def run_orchestrator():
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_math.py"]  # ajusta si tu server se llama distinto
    )

    log("MCP 🚀 lanzando server por stdio…")
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            log("MCP ✅ session inicializada")

            # Tools del MCP como LangChain tools (para el executor)
            mcp_lc_tools = await load_mcp_tools(session)
            log(f"MCP 🔧 tools cargadas para LangChain: {len(mcp_lc_tools)}")

            # Metadata de tools
            described = await session.list_tools()
            input_schemas: Dict[str, Dict[str, Any]] = {}
            tool_docs: Dict[str, str] = {}
            for t in described.tools:
                name = _get_attr(t, "name", "tool_name")
                if not name:
                    continue
                schema = _get_attr(t, "input_schema", "inputSchema", default={"type": "object"})
                desc = _get_attr(t, "description", "doc", default="")
                input_schemas[name] = schema
                tool_docs[name] = (desc or "").strip()
            log(f"MCP 📚 herramientas descubiertas: {list(input_schemas.keys())}")

            # ---------- Tools de descubrimiento (async) ----------
            @tool(
                "mcp_list_tools",
                description="Lista herramientas del MCP. Retorna JSON con [{'name':..., 'description':...}, ...].",
                return_direct=True
            )
            async def mcp_list_tools_tool() -> str:
                arr = [{"name": _get_attr(t, "name", "tool_name"),
                        "description": _get_attr(t, "description", "doc", default="")}
                       for t in described.tools]
                return json.dumps(arr, ensure_ascii=False)

            @tool(
                "mcp_get_schema",
                description="Entrega el JSON Schema de entrada de una tool del MCP por nombre.",
                return_direct=True
            )
            async def mcp_get_schema_tool(tool_name: str) -> str:
                sch = input_schemas.get(tool_name)
                if not sch:
                    return json.dumps({"error": f"tool desconocida: {tool_name}"}, ensure_ascii=False)
                return json.dumps(sch, ensure_ascii=False)

            # ---------- run_step REAL (async) ----------
            @tool(
                "run_step",
                description=(
                    "Valida args contra el JSON Schema de la tool y la ejecuta vía MCP (session.call_tool). "
                    "Retorna JSON {'ok':bool,'output':..., 'error':...}."
                ),
                return_direct=True
            )
            async def run_step(tool_name: str, step_index: int, args_json: str) -> str:
                log(f"EXEC ▶️ step {step_index} tool={tool_name}")
                try:
                    args = json.loads(args_json) if isinstance(args_json, str) else args_json
                except Exception as e:
                    err = f"args_json inválido: {e}"
                    log(f"EXEC ❌ {err}")
                    return json.dumps({"ok": False, "error": err})

                schema = input_schemas.get(tool_name)
                if not schema:
                    err = f"Tool desconocida: {tool_name}"
                    log(f"EXEC ❌ {err}")
                    return json.dumps({"ok": False, "error": err})
                try:
                    # Pre-filtrado/coerción antes de validar estrictamente
                    args = filter_and_coerce_args(args, schema)
                    validate(instance=args, schema=schema)
                except ValidationError as e:
                    err = f"[SchemaError:{tool_name}] {e.message}"
                    log(f"EXEC ❌ {err}")
                    return json.dumps({"ok": False, "error": err})

                async def _call():
                    res = await session.call_tool(tool_name, args)
                    outs = []
                    for c in res.content:
                        if getattr(c, "text", None) is not None:
                            outs.append(c.text)
                        elif getattr(c, "json", None) is not None:
                            outs.append(c.json)
                    return outs[0] if outs else None

                try:
                    out = await asyncio.wait_for(_call(), timeout=TIMEOUT_MCP_TOOL)
                    log(f"EXEC ✅ step {step_index} ← {repr(out)[:120]}")
                    return json.dumps({"ok": True, "output": out}, ensure_ascii=False)
                except asyncio.TimeoutError:
                    err = f"timeout MCP tool ({tool_name})"
                    log(f"EXEC ⏳ {err}")
                    return json.dumps({"ok": False, "error": err})
                except Exception as e:
                    err = f"call_tool failed: {e}"
                    log(f"EXEC ❌ {err}")
                    return json.dumps({"ok": False, "error": err})

            # ---------- Agentes ReAct (planner y executor) ----------
            planner_agent = create_react_agent(
                llm,
                tools=[mcp_list_tools_tool, mcp_get_schema_tool],
                prompt=PLANNER_SYS
            )
            # executor_agent = create_react_agent(
            #     llm,
            #     tools=[run_step, *mcp_lc_tools],
            #     prompt=EXECUTOR_SYS
            # )

            # ---------- Grafo LangGraph ----------
            graph = StateGraph(OrchestrationState)

            async def planner_node(state: OrchestrationState) -> OrchestrationState:
                state.tries += 1
                log(f"PLAN ▶️ intento #{state.tries}")
                msg = {"role": "user", "content": json.dumps(state.user_input, ensure_ascii=False)}
                try:
                    resp = await asyncio.wait_for(
                        planner_agent.ainvoke({"messages": [msg]}),
                        timeout=TIMEOUT_PLANNER
                    )
                except asyncio.TimeoutError:
                    state.plan = []
                    state.eval_ok = False
                    state.critique = "Planner timeout"
                    log("PLAN ⏳ timeout")
                    return state
                except Exception as e:
                    state.plan = []
                    state.eval_ok = False
                    state.critique = f"Planner failed: {e}"
                    log(f"PLAN ❌ {e}")
                    return state

                content = resp["messages"][-1].content if isinstance(resp, dict) else resp.content
                log(f"PLAN 📨 raw: {content!r}")

                try:
                    parsed = extract_json(content.strip())
                    # Soporta {"plan":[...]} o directamente [...]
                    if isinstance(parsed, list):
                        raw_plan = parsed
                    elif isinstance(parsed, dict) and "plan" in parsed:
                        raw_plan = parsed["plan"]
                    else:
                        # Si devolvió catálogo (lista de objetos con name/description) → construye plan desde user_input
                        if isinstance(parsed, list) and all(isinstance(x, dict) and "name" in x for x in parsed):
                            raw_plan = [{"tool": state.user_input.get("task"), "args": state.user_input}]
                        elif isinstance(parsed, dict):
                            raw_plan = [parsed]
                        else:
                            raise ValueError("El planner no devolvió un JSON de lista ni un objeto con 'plan'.")

                    # Normalizar pasos a {'tool','args'}
                    norm_plan: List[Dict[str, Any]] = []
                    for i, step in enumerate(raw_plan):
                        norm = normalize_plan_item(step)
                        # Filtrar/coaccionar args contra schema, si existe
                        sch = input_schemas.get(norm["tool"], {"type": "object"})
                        norm["args"] = filter_and_coerce_args(norm.get("args", {}), sch)
                        # Si args quedó vacío y hay required → intenta desde user_input
                        required = sch.get("required", [])
                        if required and any(req not in norm["args"] for req in required):
                            norm["args"].update(filter_and_coerce_args(state.user_input, sch))
                        norm_plan.append(norm)

                    # Validación estricta final
                    for i, step in enumerate(norm_plan):
                        name = step["tool"]
                        args = step.get("args", {})
                        schema = input_schemas.get(name)
                        if not schema:
                            raise ValueError(f"tool desconocida: {name}")
                        validate(instance=args, schema=schema)

                    state.plan = norm_plan
                    log(f"PLAN ✅ {len(norm_plan)} pasos: {norm_plan}")
                except Exception as e:
                    state.plan = []
                    state.eval_ok = False
                    state.critique = f"Plan inválido: {str(e)}"
                    log(f"PLAN ❌ inválido: {e}")

                    # ---- Fallback determinista: usa 'task' como tool y user_input como args válidos ----
                    try:
                        task = state.user_input.get("task")
                        if task and task in input_schemas:
                            sch = input_schemas[task]
                            auto_args = filter_and_coerce_args(state.user_input, sch)
                            if "task" in auto_args and "task" not in sch.get("properties", {}):
                                auto_args.pop("task", None)
                            validate(instance=auto_args, schema=sch)
                            state.plan = [{"tool": task, "args": auto_args}]
                            log(f"PLAN ♻️ fallback → {state.plan}")
                        else:
                            log("PLAN ♻️ fallback no aplicable (task no coincide con tools)")
                    except Exception as ee:
                        log(f"PLAN ♻️ fallback falló: {ee}")

                return state

            async def evaluator_node(state: OrchestrationState) -> OrchestrationState:
                log("EVAL ▶️ evaluando con RAGAS (llamada directa, sin agente)…")
                task = state.user_input.get("task", "")
                plan = state.plan or []
                if not plan:
                    state.eval_score = {"answer_relevancy": 0.0, "faithfulness": 0.0}
                    state.eval_ok = False
                    if not state.critique:
                        state.critique = "Plan vacío o inválido."
                    log("EVAL ❌ plan vacío/ inválido (no se llama RAGAS)")
                    return state

                used = list({p["tool"] for p in plan})
                ctx = []
                for name in used:
                    doc = tool_docs.get(name, "")
                    sch = pretty_schema(input_schemas.get(name, {"type": "object"}))
                    ctx.append(f"{name} :: {doc}\nSchema:\n{sch}")

                try:
                    # 🔧 FIX: invocar tool LangChain con ainvoke + dict
                    res = await ragas_evaluate_tool.ainvoke({
                        "task": task,
                        "plan_json": json.dumps(plan, ensure_ascii=False),
                        "tool_contexts_json": json.dumps(ctx, ensure_ascii=False)
                    })
                    # la tool devuelve un string JSON (por return_direct=True)
                    result_json = res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
                except Exception as e:
                    state.eval_score = {"answer_relevancy": 0.0, "faithfulness": 0.0}
                    state.eval_ok = False
                    state.critique = f"Evaluator call failed: {e}"
                    log(f"EVAL ❌ fallo directo: {e}")
                    return state

                try:
                    result = json.loads(result_json)
                    if "error" in result:
                        state.eval_score = {"answer_relevancy": 0.0, "faithfulness": 0.0}
                        state.eval_ok = False
                        state.critique = f"RAGAS error: {result['error']}"
                        log(f"EVAL ❌ RAGAS error: {result['error']}")
                        return state

                    scores = result.get("scores", {})
                    state.eval_score = {
                        "answer_relevancy": float(scores.get("answer_relevancy", 0.0)),
                        "faithfulness": float(scores.get("faithfulness", 0.0)),
                    }
                    state.eval_ok = bool(result.get("ok", False))
                    state.critique = result.get("critique", "")
                    log(f"EVAL ✅ ok={state.eval_ok} | scores={state.eval_score} | critique={state.critique}")
                    return state
                except Exception as e:
                    state.eval_score = {"answer_relevancy": 0.0, "faithfulness": 0.0}
                    state.eval_ok = False
                    state.critique = f"Evaluator parse error: {str(e)}"
                    log(f"EVAL ❌ parse: {e}")
                    return state

            async def executor_node(state: OrchestrationState) -> OrchestrationState:
                log("EXEC ▶️ ejecutando plan (directo, sin agente)…")
                plan = state.plan or []
                outputs: List[Any] = []

                if not plan:
                    state.execution_outputs = []
                    state.final_answer = "Plan vacío"
                    log("EXEC ❌ plan vacío")
                    return state

                for idx, step in enumerate(plan):
                    name = step.get("tool")
                    args = step.get("args", {})
                    if not name:
                        outputs.append({"error": f"Paso {idx} sin 'tool'"})
                        log(f"EXEC ❌ paso {idx} sin 'tool'")
                        continue

                    # Validación final (por si cambió algo)
                    schema = input_schemas.get(name)
                    if not schema:
                        err = f"Tool desconocida: {name}"
                        outputs.append({"error": err})
                        log(f"EXEC ❌ {err}")
                        continue
                    try:
                        # filtrado/coerción de tipos
                        args = filter_and_coerce_args(args, schema)
                        validate(instance=args, schema=schema)
                    except ValidationError as e:
                        err = f"[SchemaError:{name}] {e.message}"
                        outputs.append({"error": err})
                        log(f"EXEC ❌ {err}")
                        continue

                    log(f"EXEC ▶️ step {idx+1}/{len(plan)} tool={name} args={args}")

                    async def _call():
                        res = await session.call_tool(name, args)
                        outs = []
                        for c in res.content:
                            if getattr(c, "text", None) is not None:
                                outs.append(c.text)
                            elif getattr(c, "json", None) is not None:
                                outs.append(c.json)
                        return outs[0] if outs else None

                    try:
                        out = await asyncio.wait_for(_call(), timeout=TIMEOUT_MCP_TOOL)
                        outputs.append({"ok": True, "tool": name, "output": out})
                        log(f"EXEC ✅ step {idx+1} ← {repr(out)[:120]}")
                    except asyncio.TimeoutError:
                        err = f"timeout MCP tool ({name})"
                        outputs.append({"ok": False, "tool": name, "error": err})
                        log(f"EXEC ⏳ {err}")
                    except Exception as e:
                        err = f"call_tool failed: {e}"
                        outputs.append({"ok": False, "tool": name, "error": err})
                        log(f"EXEC ❌ {err}")

                state.execution_outputs = outputs
                # heurística: última salida “buena” o el último elemento
                good = [o for o in outputs if isinstance(o, dict) and o.get("ok")]
                state.final_answer = (good[-1]["output"] if good else outputs[-1]) if outputs else None
                log(f"EXEC 🏁 final={repr(state.final_answer)[:120]}")
                return state


            graph.add_node("planificador", planner_node)
            graph.add_node("evaluador", evaluator_node)
            graph.add_node("ejecutor", executor_node)
            graph.set_entry_point("planificador")
            graph.add_edge("planificador", "evaluador")

            def eval_router(state: OrchestrationState):
                if state.eval_ok:
                    return "ejecutor"
                if state.tries < 3:
                    log("FLOW 🔁 reintento de planificación…")
                    return "planificador"
                log("FLOW 🧱 límite de reintentos alcanzado")
                return END

            graph.add_conditional_edges("evaluador", eval_router, {
                "ejecutor": "ejecutor",
                "planificador": "planificador",
                END: END
            })
            graph.add_edge("ejecutor", END)

            app = graph.compile()

            # ============================
            # DEMOS
            # ============================
            log("DEMO ▶️ Caso 1 (suma)")
            s1 = OrchestrationState(user_input={"task": "calcular_suma", "a": 3, "b": 5})
            f1 = await app.ainvoke(s1)
            res1 = f1 if isinstance(f1, dict) else f1.__dict__
            log(f"DEMO1 ✅ tries={res1.get('tries')} scores={res1.get('eval_score')} ok={res1.get('eval_ok')} final={res1.get('final_answer')}")

            log("DEMO ▶️ Caso 2 (multiplicación)")
            s2 = OrchestrationState(user_input={"task": "calcular_multiplicacion", "a": 6, "b": 7})
            f2 = await app.ainvoke(s2)
            res2 = f2 if isinstance(f2, dict) else f2.__dict__
            log(f"DEMO2 ✅ tries={res2.get('tries')} scores={res2.get('eval_score')} ok={res2.get('eval_ok')} final={res2.get('final_answer')}")

if __name__ == "__main__":
    asyncio.run(run_orchestrator())
