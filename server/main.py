import asyncio
import json
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import numpy as np
import math

from gridpulse.core.grid_env import GridPulseEnv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GridPulseServer")

app = FastAPI(title="GridPulse Research API", version="1.0.0")

# CORS middleware to allow connection from Vite frontend and mobile WebView
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def sanitize_floats(obj):
    if isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_floats(x) for x in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    return obj

# Global Simulation state
class GlobalSimManager:
    def __init__(self):
        self.env = GridPulseEnv()
        self.env.reset()
        self.speed = 1.0  # 1.0 = 2 seconds per step
        self.is_running = True
        self.force_congestion = False
        self.connections: List[WebSocket] = []
        self.event_history = []
        self.current_telemetry = {}
        self.ai_logs = []  # LLM advisor decisions and reasons
        
    def reset(self):
        self.env.reset()
        self.event_history = []
        self.ai_logs = []
        self.force_congestion = False
        
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.connections.append(websocket)
        logger.info(f"New WebSocket client connected. Total connections: {len(self.connections)}")
        # Send initial state
        await websocket.send_json(sanitize_floats(self.current_telemetry))
        
    def disconnect(self, websocket: WebSocket):
        if websocket in self.connections:
            self.connections.remove(websocket)
            logger.info(f"WebSocket client disconnected. Remaining connections: {len(self.connections)}")
            
    async def broadcast(self, data: dict):
        clean_data = sanitize_floats(data)
        for connection in self.connections:
            try:
                await connection.send_json(clean_data)
            except Exception:
                # Handle dead connections silently
                pass

sim_manager = GlobalSimManager()

# Background task to run simulation
async def sim_loop():
    logger.info("Starting simulation loop background task...")
    while True:
        try:
            if sim_manager.is_running:
                env = sim_manager.env
                
                # Check for force congestion flag
                # If set, we artificially boost baseline loads by 1.8x at the next step
                if sim_manager.force_congestion:
                    # Apply load boost
                    sim_manager.force_congestion = False
                    # Artificially trigger high baseline by scaling zone base loads
                    env.zone_base_loads *= 1.8
                    logger.info("Forcing grid congestion! Zone demands scaled 1.8x.")
                    sim_manager.ai_logs.append({
                        "timestamp": f"Hour {env.current_step % 24:02d}:00",
                        "type": "SYSTEM",
                        "message": "Forced grid demand peak. Simulating extreme load spike (1.8x baseline)."
                    })
                    
                # Run step
                # Heuristic actions (pricing response from ML worker equivalent)
                actions = {}
                for agent in env.agents:
                    z_idx = env.agents.index(agent)
                    target = env.target_reductions[z_idx]
                    max_load = env.zone_base_loads[z_idx]
                    
                    # Heuristic worker pricing multiplier
                    m = 1.0 + 2.0 * (target / max(1.0, max_load))
                    limit = 1.2 if env.india_mode else 3.0
                    m = float(np.clip(m, 1.0, limit))
                    actions[agent] = np.array([m], dtype=np.float32)
                    
                # Step
                obs, rewards, terminations, truncations, infos = env.step(actions)
                
                # Restore base loads if they were forced
                # After 1 step of forced congestion, we restore them so pricing has a chance to clear it
                if env.zone_base_loads[0] > sim_manager.env.sim.baseline_p_mw[0] * 1.5:
                    # restore
                    env.zone_base_loads = np.zeros(8)
                    for z_idx, z in enumerate(env.sim.zones):
                        buses = z["buses"]
                        env.zone_base_loads[z_idx] = env.sim.baseline_p_mw[env.sim.net.load.bus.isin(buses)].sum()
                        
                # Log any new congestion event
                if env.congestion_event_active and (len(sim_manager.event_history) == 0 or sim_manager.event_history[-1]["end_step"] is not None):
                    # Start new event
                    worst_line = max(env.sim.congested_lines, key=lambda x: x["loading"])
                    event = {
                        "id": len(sim_manager.event_history) + 1,
                        "start_step": env.current_step - 1,
                        "end_step": None,
                        "line_id": worst_line["line_id"],
                        "peak_loading": worst_line["loading"],
                        "mw_shed": 0.0
                    }
                    sim_manager.event_history.append(event)
                    sim_manager.ai_logs.append({
                        "timestamp": f"Hour {env.current_step - 1 % 24:02d}:00",
                        "type": "ALERT",
                        "message": f"CONGESTION DETECTED: Line {worst_line['line_id']} exceeded 95% threshold (loading: {worst_line['loading']:.1f}%)."
                    })
                elif not env.congestion_event_active and len(sim_manager.event_history) > 0 and sim_manager.event_history[-1]["end_step"] is None:
                    # End active event
                    sim_manager.event_history[-1]["end_step"] = env.current_step - 1
                    sim_manager.event_history[-1]["mw_shed"] = env.metrics["mw_shed"]
                    sim_manager.ai_logs.append({
                        "timestamp": f"Hour {env.current_step - 1 % 24:02d}:00",
                        "type": "SUCCESS",
                        "message": f"Congestion cleared successfully via dynamic pricing. Network restored to nominal parameters."
                    })
                    
                # Format current telemetry
                net = env.sim.net
                lines_data = []
                for idx in net.line.index:
                    f_bus = int(net.line.from_bus.values[idx])
                    t_bus = int(net.line.to_bus.values[idx])
                    loading = float(net.res_line.loading_percent.values[idx]) if env.sim.last_load_flow_converged else 0.0
                    flow = float(net.res_line.p_from_mw.values[idx]) if env.sim.last_load_flow_converged else 0.0
                    lines_data.append({
                        "id": int(idx),
                        "from_bus": f_bus,
                        "to_bus": t_bus,
                        "loading": loading,
                        "flow_mw": flow
                    })
                    
                zones_data = []
                for z_idx, agent in enumerate(env.agents):
                    zones_data.append({
                        "name": env.config["zones"][z_idx]["name"],
                        "buses": env.config["zones"][z_idx]["buses"],
                        "demand_mw": float(env.sim.net.load.loc[env.sim.net.load.bus.isin(env.config["zones"][z_idx]["buses"]), "p_mw"].sum()),
                        "target_reduction_mw": float(env.target_reductions[z_idx]),
                        "tariff_multiplier": float(env.tariff_history[agent][-1]),
                        "elasticity_ema": float(env.elasticity_ema[agent]),
                        "compliance_avg": float(np.mean(env.compliance_history[agent]))
                    })
                    
                telemetry = {
                    "hour": env.current_step % 24,
                    "manager_mode": env.manager_mode,
                    "india_mode": env.india_mode,
                    "speed": sim_manager.speed,
                    "is_running": sim_manager.is_running,
                    "active_event": env.congestion_event_active,
                    "event_deadline": env.event_deadline,
                    "lines": lines_data,
                    "zones": zones_data,
                    "kpis": {
                        "min_voltage_pu": float(env.metrics["min_voltage_pu"]),
                        "events_detected": env.metrics["events_detected"],
                        "events_cleared_by_pricing": env.metrics["events_cleared_by_pricing"],
                        "total_opf_cost_rs": float(env.metrics["total_opf_cost"]),
                        "generation_cost_rs": float(env.metrics["generation_cost"]),
                        "mw_shed": float(env.metrics["mw_shed"]),
                        "carbon_intensity": float(env.metrics["carbon_intensity"]),
                        "renewable_share": float(env.metrics["renewable_share"]),
                        "solar_mw": float(env.metrics["solar_mw"]),
                        "wind_mw": float(env.metrics["wind_mw"])
                    },
                    "ai_logs": sim_manager.ai_logs[-15:] # keep last 15
                }
                
                sim_manager.current_telemetry = sanitize_floats(telemetry)
                await sim_manager.broadcast(telemetry)
                
                # Loop reset at end of day
                if env.current_step >= env.max_steps:
                    sim_manager.reset()
                    
            # Compute delay based on speed
            delay = max(0.2, 3.0 / sim_manager.speed)
            await asyncio.sleep(delay)
        except Exception as e:
            logger.error(f"Error in simulation loop: {e}", exc_info=True)
            await asyncio.sleep(3.0)

# REST Models
class ModeRequest(BaseModel):
    mode: str  # "deterministic" | "llm_advised" | "llm"

class SpeedRequest(BaseModel):
    speed: float

class QuestionRequest(BaseModel):
    question: str

@app.on_event("startup")
async def startup_event():
    # Start background loop task
    asyncio.create_task(sim_loop())

@app.get("/state")
async def get_state():
    return sim_manager.current_telemetry

@app.get("/event-history")
async def get_event_history():
    return sim_manager.event_history

@app.post("/manager-mode")
async def set_manager_mode(req: ModeRequest):
    if req.mode not in ["deterministic", "llm_advised", "llm"]:
        raise HTTPException(status_code=400, detail="Invalid manager mode. Choose: deterministic, llm_advised, llm")
    sim_manager.env.manager_mode = req.mode
    sim_manager.ai_logs.append({
        "timestamp": f"Hour {sim_manager.env.current_step % 24:02d}:00",
        "type": "SYSTEM",
        "message": f"Manager mode switched to: {req.mode.upper()}."
    })
    return {"status": "ok", "mode": req.mode}

@app.post("/speed")
async def set_speed(req: SpeedRequest):
    if req.speed <= 0:
        raise HTTPException(status_code=400, detail="Speed must be positive")
    sim_manager.speed = req.speed
    return {"status": "ok", "speed": req.speed}

@app.post("/force-congestion")
async def force_congestion():
    sim_manager.force_congestion = True
    return {"status": "ok", "message": "Congestion event scheduled for next timestep."}

@app.post("/reset")
async def reset_simulation():
    sim_manager.reset()
    return {"status": "ok", "message": "Simulation reset successfully."}

@app.post("/explain")
async def explain_grid():
    env = sim_manager.env
    try:
        # Ask Claude to explain the current situation
        state_summary = {
            "hour": env.current_step % 24,
            "manager_mode": env.manager_mode,
            "active_event": env.congestion_event_active,
            "min_voltage_pu": float(env.metrics["min_voltage_pu"]),
            "congested_lines_count": len(env.sim.congested_lines),
            "mw_shed": float(env.metrics["mw_shed"])
        }
        explanation = env.ai_layer.grid_copilot_q_a(
            state_summary, 
            "Provide a brief, senior-engineer summary of what is happening in the grid right now and why."
        )
        return {"explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/report")
async def get_incident_report():
    env = sim_manager.env
    # Generate report for last event or current status
    event_details = {
        "hour": env.current_step % 24,
        "congested_lines": [{"id": int(l["line_id"]), "loading": float(l["loading"])} for l in env.sim.congested_lines],
        "kpis": {
            "cleared_events": env.metrics["events_cleared_by_pricing"],
            "total_shed_mw": float(env.metrics["mw_shed"])
        }
    }
    try:
        report = env.ai_layer.generate_operator_report(event_details)
        return {"report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/notify")
async def get_notifications(lang: str = "en"):
    env = sim_manager.env
    event_details = {
        "active_event": env.congestion_event_active,
        "deadline_hours": env.event_deadline
    }
    try:
        notification = env.ai_layer.generate_consumer_notification(event_details, lang=lang)
        return {"notification": notification}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/copilot")
async def copilot_ask(req: QuestionRequest):
    env = sim_manager.env
    # Build a concise state representation to pass as context
    state_context = {
        "hour": env.current_step % 24,
        "mode": env.manager_mode,
        "india_mode": env.india_mode,
        "voltages": [float(env.sim.net.res_bus.vm_pu.values[i]) for i in [0, 4, 8, 12, 16, 20, 24, 28]], # sample voltages
        "congested_lines": [{"id": int(l["line_id"]), "loading": float(l["loading"])} for l in env.sim.congested_lines],
        "avg_multiplier": float(env.metrics["mean_tariff_multiplier"]),
        "total_curtailment_mw": float(env.metrics["mw_shed"])
    }
    try:
        answer = env.ai_layer.grid_copilot_q_a(state_context, req.question)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# WebSocket connection
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await sim_manager.connect(websocket)
    try:
        while True:
            # Keep connection alive, listen for control messages from the client
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # Client commands over WS
            action = message.get("action")
            if action == "set_mode":
                mode = message.get("mode")
                if mode in ["deterministic", "llm_advised", "llm"]:
                    sim_manager.env.manager_mode = mode
                    sim_manager.ai_logs.append({
                        "timestamp": f"Hour {sim_manager.env.current_step % 24:02d}:00",
                        "type": "SYSTEM",
                        "message": f"Manager mode set to: {mode.upper()} via WebSocket."
                    })
            elif action == "set_speed":
                speed = float(message.get("speed", 1.0))
                sim_manager.speed = speed
            elif action == "force_congestion":
                sim_manager.force_congestion = True
            elif action == "reset":
                sim_manager.reset()
                sim_manager.ai_logs.append({
                    "timestamp": f"Hour 00:00",
                    "type": "SYSTEM",
                    "message": "Simulation reset and restarted."
                })
    except WebSocketDisconnect:
        sim_manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket connection error: {e}")
        sim_manager.disconnect(websocket)

# Serve static files from compiled Vite app if the directory exists
import os
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client", "dist")
if os.path.exists(static_dir):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
else:
    logger.warning(f"Static directory not found at {static_dir}. Vite app needs to be compiled first ('npm run build').")
