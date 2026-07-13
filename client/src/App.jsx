import React, { useState, useEffect, useRef } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, Html } from '@react-three/drei';
import * as THREE from 'three';
import { 
  Activity, ShieldAlert, Cpu, CheckCircle2, 
  RotateCcw, AlertTriangle, Send, BookOpen, 
  UserCheck, Volume2, Globe, Flame
} from 'lucide-react';

// --- IEEE 33-Bus Layout Configurations ---
const BUS_POSITIONS = {
  0: [0, 0, 0],
  // Trunk path 1 to 17 (along positive X)
  1: [2, 0, 0],
  2: [4, 0, 0],
  3: [6, 0, 0.2],
  4: [8, 0, 0.4],
  5: [10, 0, 0.5],
  6: [12, 0, 0.4],
  7: [14, 0, 0.2],
  8: [16, 0, 0],
  9: [18, 0, -0.2],
  10: [20, 0, -0.4],
  11: [22, 0, -0.5],
  12: [24, 0, -0.4],
  13: [26, 0, -0.2],
  14: [28, 0, 0],
  15: [30, 0, 0.2],
  16: [32, 0, 0.4],
  17: [34, 0, 0.5],
  // Branch path 18 to 21 (from bus 1, along positive Z)
  18: [2, 0, 2],
  19: [2, 0, 4],
  20: [2, 0, 6],
  21: [2, 0, 8],
  // Branch path 22 to 24 (from bus 2, along negative Z)
  22: [4, 0, -2],
  23: [4, 0, -4],
  24: [4, 0, -6],
  // Branch path 25 to 32 (from bus 5, along negative Z/X)
  25: [10, 0, -2],
  26: [10, 0, -4],
  27: [10, 0, -6],
  28: [10, 0, -8],
  29: [12, 0, -8],
  30: [14, 0, -8],
  31: [16, 0, -8],
  32: [18, 0, -8],
};

const LINE_CONNECTIONS = [
  // Trunk
  [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], 
  [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 16], [16, 17],
  // Branch 1 (from bus 1)
  [1, 18], [18, 19], [19, 20], [20, 21],
  // Branch 2 (from bus 2)
  [2, 22], [22, 23], [23, 24],
  // Branch 3 (from bus 5)
  [5, 25], [25, 26], [26, 27], [27, 28], [28, 29], [29, 30], [30, 31], [31, 32]
];

// Map bus to zone index (0 to 7)
const BUS_TO_ZONE = {};
const ZONES_CFG = [
  [1, 2, 3, 4],     // Zone 1
  [5, 6, 7, 8],     // Zone 2
  [9, 10, 11, 12],  // Zone 3
  [13, 14, 15, 16], // Zone 4
  [17, 18, 19, 20], // Zone 5
  [21, 22, 23, 24], // Zone 6
  [25, 26, 27, 28], // Zone 7
  [29, 30, 31, 32]  // Zone 8
];
ZONES_CFG.forEach((buses, zIdx) => {
  buses.forEach(b => { BUS_TO_ZONE[b] = zIdx; });
});

// Helper: Calculate average coordinates for 8 zone centers
const ZONE_CENTERS = ZONES_CFG.map(buses => {
  let sum = [0, 0, 0];
  buses.forEach(b => {
    const pos = BUS_POSITIONS[b];
    sum[0] += pos[0];
    sum[1] += pos[1];
    sum[2] += pos[2];
  });
  return [sum[0] / buses.length, sum[1] / buses.length + 0.3, sum[2] / buses.length];
});

// --- Scene 1: Spinning Transformer Component ---
function Transformer({ onClick, flyIn }) {
  const meshRef = useRef();
  
  useFrame((state, delta) => {
    if (meshRef.current) {
      // Rotate slowly, speed up if flying in
      meshRef.current.rotation.y += delta * (flyIn ? 5.0 : 0.4);
      if (flyIn) {
        meshRef.current.position.z -= delta * 15.0; // fly-through effect
      }
    }
  });

  return (
    <group ref={meshRef} onClick={onClick}>
      {/* Core Body */}
      <mesh position={[0, 0, 0]}>
        <boxGeometry args={[3, 2.5, 2]} />
        <meshStandardMaterial color="#2E3A4E" metalness={0.8} roughness={0.2} />
      </mesh>
      
      {/* Cooling Fins */}
      {[-1.6, 1.6].map((x, i) => (
        <group key={i} position={[x, 0, 0]}>
          {[-0.8, -0.4, 0, 0.4, 0.8].map((z, j) => (
            <mesh key={j} position={[0, 0, z]}>
              <boxGeometry args={[0.1, 2.2, 0.3]} />
              <meshStandardMaterial color="#1B2535" metalness={0.9} roughness={0.1} />
            </mesh>
          ))}
        </group>
      ))}

      {/* Bushings (Top Insulators) */}
      {[-0.8, 0, 0.8].map((x, i) => (
        <group key={i} position={[x, 1.6, 0]}>
          <mesh>
            <cylinderGeometry args={[0.15, 0.25, 0.8, 8]} />
            <meshStandardMaterial color="#8E9BB0" roughness={0.4} />
          </mesh>
          {/* Porcelain Rings */}
          {[0.2, 0, -0.2].map((y, j) => (
            <mesh key={j} position={[0, y, 0]}>
              <torusGeometry args={[0.2, 0.05, 8, 16]} />
              <meshStandardMaterial color="#6B778D" />
            </mesh>
          ))}
          {/* Terminal Cap */}
          <mesh position={[0, 0.45, 0]}>
            <sphereGeometry args={[0.1, 8, 8]} />
            <meshStandardMaterial color="#00F2FE" emissive="#00F2FE" emissiveIntensity={0.5} />
          </mesh>
        </group>
      ))}
      
      {/* Ambient glowing wire connectors */}
      <mesh position={[0, 0, 1.1]}>
        <boxGeometry args={[1.5, 0.2, 0.1]} />
        <meshStandardMaterial color="#00F2FE" emissive="#00F2FE" emissiveIntensity={0.8} />
      </mesh>
    </group>
  );
}

// --- Scene 2: 3D Radial Grid Component ---
function RadialGrid({ lines, zones, activeZone, setActiveZone }) {
  const lineMeshRefs = useRef([]);
  const [pulseProgress, setPulseProgress] = useState(0);

  // Animate energy pulses along paths
  useFrame((state, delta) => {
    setPulseProgress(prev => (prev + delta * 0.5) % 1.0);
  });

  // Get line loading properties
  const getLineColor = (lineId) => {
    const line = lines.find(l => l.id === lineId);
    if (!line) return "#00E676";
    if (line.loading <= 50) return "#00E676"; // green
    if (line.loading <= 95) return "#FFD600"; // amber
    return "#FF1744"; // pulsing red
  };

  return (
    <group>
      {/* Draw Tube Lines */}
      {LINE_CONNECTIONS.map(([fromId, toId], idx) => {
        const p1 = BUS_POSITIONS[fromId];
        const p2 = BUS_POSITIONS[toId];
        
        // Find line ID in telemetry
        const lineTelemetry = lines.find(l => l.from_bus === fromId && l.to_bus === toId) || 
                              lines.find(l => l.from_bus === toId && l.to_bus === fromId);
        const lineId = lineTelemetry ? lineTelemetry.id : idx;
        const color = getLineColor(lineId);
        const loading = lineTelemetry ? lineTelemetry.loading : 10.0;
        
        // Compute cylinder math
        const start = new THREE.Vector3(...p1);
        const end = new THREE.Vector3(...p2);
        const distance = start.distanceTo(end);
        const position = start.clone().add(end).multiplyScalar(0.5);
        const direction = end.clone().sub(start).normalize();
        const up = new THREE.Vector3(0, 1, 0);
        const quaternion = new THREE.Quaternion().setFromUnitVectors(up, direction);

        // Pulse scale if congested
        const scale = loading > 95 ? 1.0 + Math.sin(Date.now() * 0.01) * 0.15 : 1.0;
        const radius = (loading > 95 ? 0.12 : 0.06) * scale;

        return (
          <group key={idx}>
            {/* Main branch tube */}
            <mesh position={position} quaternion={quaternion}>
              <cylinderGeometry args={[radius, radius, distance, 8]} />
              <meshStandardMaterial color={color} emissive={color} emissiveIntensity={loading > 95 ? 0.7 : 0.15} />
            </mesh>
            
            {/* Animated Energy Pulse along active line */}
            {loading > 10.0 && (
              <mesh position={start.clone().lerp(end, pulseProgress)}>
                <sphereGeometry args={[radius * 1.8, 8, 8]} />
                <meshBasicMaterial color="#00F2FE" />
              </mesh>
            )}
          </group>
        );
      })}

      {/* Draw Bus Nodes */}
      {Object.entries(BUS_POSITIONS).map(([busStr, pos]) => {
        const busId = parseInt(busStr);
        const isSlack = busId === 0;
        
        return (
          <mesh key={busId} position={pos}>
            <sphereGeometry args={[isSlack ? 0.25 : 0.1, 16, 16]} />
            <meshStandardMaterial 
              color={isSlack ? "#8A2BE2" : "#8E9BB0"} 
              emissive={isSlack ? "#8A2BE2" : "#000000"} 
              emissiveIntensity={0.5} 
            />
          </mesh>
        );
      })}

      {/* Draw 8 Interactive Zone Spheres */}
      {ZONE_CENTERS.map((pos, zIdx) => {
        const zoneData = zones[zIdx];
        const multiplier = zoneData ? zoneData.tariff_multiplier : 1.0;
        const isTargeted = zoneData && zoneData.target_reduction_mw > 0.01;
        const isActive = activeZone === zIdx;
        
        // Zone color: violet if priced, cyan if nominal
        const color = multiplier > 1.01 ? "#8A2BE2" : "#00F2FE";
        const scale = isActive ? 1.5 : (isTargeted ? 1.25 : 1.0);

        return (
          <group key={zIdx} position={pos}>
            {/* Glow Ring */}
            <mesh onClick={() => setActiveZone(zIdx)}>
              <sphereGeometry args={[0.35 * scale, 16, 16]} />
              <meshStandardMaterial 
                color={color} 
                emissive={color} 
                emissiveIntensity={multiplier > 1.01 ? 0.9 : 0.4} 
                transparent 
                opacity={0.8}
              />
            </mesh>
            {/* HUD Floating tag */}
            <Html distanceFactor={10} position={[0, 0.6, 0]} center>
              <div 
                onClick={() => setActiveZone(zIdx)}
                className={`px-2 py-0.5 rounded text-[10px] font-mono cursor-pointer border select-none transition-all ${
                  isActive 
                    ? "bg-[#00F2FE] text-[#0B0F19] border-[#00F2FE]" 
                    : multiplier > 1.01 
                      ? "bg-[#8A2BE2]/20 text-[#D8B4FE] border-[#8A2BE2]" 
                      : "bg-[#0B0F19]/80 text-[#8E9BB0] border-gray-700"
                }`}
              >
                Z{zIdx + 1}:{multiplier.toFixed(1)}x
              </div>
            </Html>
          </group>
        );
      })}
    </group>
  );
}

// --- Main App Component ---
export default function App() {
  const [scene, setScene] = useState('hero'); // 'hero' | 'grid'
  const [flyIn, setFlyIn] = useState(false);
  const [telemetry, setTelemetry] = useState(null);
  const [activeZone, setActiveZone] = useState(0);
  
  // Controls & AI states
  const [wsConnected, setWsConnected] = useState(false);
  const [managerMode, setManagerMode] = useState('deterministic');
  const [indiaMode, setIndiaMode] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [isForced, setIsForced] = useState(false);
  
  // Claude Q&A/Report States
  const [question, setQuestion] = useState("");
  const [copilotAnswer, setCopilotAnswer] = useState("");
  const [copilotLoading, setCopilotLoading] = useState(false);
  
  const [incidentReport, setIncidentReport] = useState("");
  const [reportLoading, setReportLoading] = useState(false);
  
  const [notification, setNotification] = useState("");
  const [notifyLang, setNotifyLang] = useState("en");
  const [notifyLoading, setNotifyLoading] = useState(false);
  
  const wsRef = useRef(null);
  const logsEndRef = useRef(null);

  // Setup WebSocket connection
  useEffect(() => {
    const logger = console;
    const connectWS = () => {
      // Connect to local FastAPI ws
      const wsUrl = `ws://${window.location.hostname}:8000/ws`;
      logger.log(`Connecting to WebSocket at ${wsUrl}`);
      const ws = new WebSocket(wsUrl);
      
      ws.onopen = () => {
        setWsConnected(true);
        logger.log("WebSocket connected!");
      };
      
      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data && data.zones) {
            setTelemetry(data);
            setManagerMode(data.manager_mode);
            setIndiaMode(data.india_mode);
            setSpeed(data.speed);
          }
        } catch (e) {
          logger.error("Error parsing telemetry WebSocket data", e);
        }
      };
      
      ws.onclose = () => {
        setWsConnected(false);
        logger.log("WebSocket connection lost. Retrying in 3 seconds...");
        setTimeout(connectWS, 3000);
      };
      
      wsRef.current = ws;
    };
    
    // Polyfill logger for browser console
    window.logger = {
      info: (msg) => console.log(`[INFO] ${msg}`),
      error: (msg) => console.error(`[ERROR] ${msg}`)
    };
    
    connectWS();
    
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  // Scroll logs automatically
  useEffect(() => {
    if (logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [telemetry?.ai_logs]);

  // Handle Scene 1 to Scene 2 transition on click
  const handleTransformerClick = () => {
    setFlyIn(true);
    setTimeout(() => {
      setScene('grid');
    }, 1000);
  };

  // WS Control triggers
  const triggerSetMode = (mode) => {
    if (wsRef.current && wsConnected) {
      wsRef.current.send(JSON.stringify({ action: "set_mode", mode }));
      setManagerMode(mode);
    }
  };

  const triggerSetSpeed = (newSpeed) => {
    if (wsRef.current && wsConnected) {
      wsRef.current.send(JSON.stringify({ action: "set_speed", speed: parseFloat(newSpeed) }));
      setSpeed(newSpeed);
    }
  };

  const triggerForceCongestion = () => {
    if (wsRef.current && wsConnected) {
      wsRef.current.send(JSON.stringify({ action: "force_congestion" }));
      setIsForced(true);
      setTimeout(() => setIsForced(false), 2000);
    }
  };

  const triggerReset = () => {
    if (wsRef.current && wsConnected) {
      wsRef.current.send(JSON.stringify({ action: "reset" }));
      setCopilotAnswer("");
      setIncidentReport("");
      setNotification("");
    }
  };

  // REST API calls to Claude AI features
  const askCopilot = async () => {
    if (!question.trim()) return;
    setCopilotLoading(true);
    setCopilotAnswer("");
    try {
      const res = await fetch(`http://${window.location.hostname}:8000/copilot`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question })
      });
      const data = await res.json();
      setCopilotAnswer(data.answer);
    } catch (e) {
      setCopilotAnswer("Copilot Offline: Verify backend is running on port 8000.");
    } finally {
      setCopilotLoading(false);
    }
  };

  const fetchReport = async () => {
    setReportLoading(true);
    setIncidentReport("");
    try {
      const res = await fetch(`http://${window.location.hostname}:8000/report`, { method: "POST" });
      const data = await res.json();
      setIncidentReport(data.report);
    } catch (e) {
      setIncidentReport("Failed to generate report. Is server active?");
    } finally {
      setReportLoading(false);
    }
  };

  const fetchNotification = async () => {
    setNotifyLoading(true);
    setNotification("");
    try {
      const res = await fetch(`http://${window.location.hostname}:8000/notify?lang=${notifyLang}`);
      const data = await res.json();
      setNotification(data.notification);
    } catch (e) {
      setNotification("Failed to fetch alert message.");
    } finally {
      setNotifyLoading(false);
    }
  };

  return (
    <div className="w-screen h-screen flex bg-[#0B0F19] text-white overflow-hidden relative select-none">
      
      {/* Top Banner Status Badge */}
      <div className="absolute top-4 left-4 z-50 flex items-center gap-3">
        <div className="px-3 py-1 bg-cyan-950/60 border border-[#00F2FE]/30 rounded-full flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-[#00F2FE] pulse-glow' : 'bg-[#FF3B30]'}`} />
          <span className="text-[11px] font-mono tracking-widest text-[#8E9BB0]">
            {wsConnected ? 'LIVE SIM — RESEARCH BUILD' : 'CONNECTION OFFLINE'}
          </span>
        </div>
        {telemetry?.india_mode && (
          <div className="px-2 py-0.5 bg-violet-950/50 border border-[#8A2BE2]/40 rounded text-[10px] font-mono text-purple-300">
            INDIA TODAY-RULES CAPPED (1.2x)
          </div>
        )}
      </div>

      {scene === 'hero' ? (
        // ================= SCENE 1: HERO VIEW (TRANSFORMER SPECIFICATION SHEET) =================
        <div className="w-full h-full flex flex-col items-center justify-center p-6 relative">
          
          <div className="text-center mb-8 max-w-xl">
            <h1 className="text-4xl font-semibold tracking-tight glow-cyan mb-2">GridPulse Dynamic Tariffs</h1>
            <p className="text-sm text-[#8E9BB0]">
              Explore a decentralized Manager-Worker multi-agent simulation regulating substation bottlenecks via continuous real-time tariffs.
            </p>
          </div>

          <div className="w-full max-w-[450px] aspect-[4/3] cursor-pointer relative border border-dashed border-[#00F2FE]/20 rounded-xl overflow-hidden hover:border-[#00F2FE]/50 transition-all">
            <Canvas camera={{ position: [0, 0, 5], fov: 50 }}>
              <ambientLight intensity={1.5} />
              <pointLight position={[5, 5, 5]} intensity={1.0} />
              <Transformer onClick={handleTransformerClick} flyIn={flyIn} />
              <OrbitControls enableZoom={false} autoRotate={!flyIn} autoRotateSpeed={1.5} />
            </Canvas>
            <div className="absolute bottom-4 left-0 right-0 text-center pointer-events-none">
              <span className="text-xs font-mono text-[#00F2FE] tracking-widest pulse-glow">
                [ CLICK TRANSFORMER TO ENTER SIMULATION ROOM ]
              </span>
            </div>
          </div>

          <div className="glass-panel p-5 mt-8 w-[500px] text-xs font-mono">
            <div className="flex justify-between border-b border-gray-800 pb-2 mb-2">
              <span className="text-[#8E9BB0]">Substation ID:</span>
              <span className="text-[#00F2FE]">SUB_IEEE_33_MAIN</span>
            </div>
            <div className="flex justify-between border-b border-gray-800 pb-2 mb-2">
              <span className="text-[#8E9BB0]">Nominal Rating:</span>
              <span>100 MVA | 110 kV / 33 kV Radial Fdr</span>
            </div>
            <div className="flex justify-between border-b border-gray-800 pb-2 mb-2">
              <span className="text-[#8E9BB0]">Operating Temp:</span>
              <span>65.2 °C (Oil Natural Air Natural)</span>
            </div>
            <div className="flex justify-between pb-1">
              <span className="text-[#8E9BB0]">Base Utility Tariff:</span>
              <span className="text-[#8A2BE2]">₹8.00 / kWh Base</span>
            </div>
          </div>
        </div>
      ) : (
        // ================= SCENE 2: GRID CONTROL ROOM VIEW =================
        <div className="w-full h-full flex flex-col md:flex-row overflow-hidden">
          
          {/* Main 3D Canvas Visualizer */}
          <div className="w-full h-[45vh] md:h-full md:flex-grow relative">
            <Canvas camera={{ position: [17, 15, 25], fov: 45 }}>
              <color attach="background" args={["#0B0F19"]} />
              <ambientLight intensity={1.0} />
              <directionalLight position={[10, 15, 10]} intensity={1.5} />
              
              <RadialGrid 
                lines={telemetry?.lines || []} 
                zones={telemetry?.zones || []} 
                activeZone={activeZone}
                setActiveZone={setActiveZone}
              />
              
              <OrbitControls target={[17, 0, 0]} minDistance={5} maxDistance={50} maxPolarAngle={Math.PI/2 - 0.05} />
            </Canvas>

            {/* Float Speed & Control overlay on Canvas bottom */}
            <div className="absolute bottom-6 left-6 z-40 flex items-center gap-4">
              <div className="glass-panel px-4 py-2 flex items-center gap-4 text-xs font-mono">
                <span className="text-[#8E9BB0]">STEP RESOLUTION speed:</span>
                <div className="flex items-center gap-2">
                  {[0.5, 1.0, 2.0, 5.0].map((s) => (
                    <button 
                      key={s} 
                      onClick={() => triggerSetSpeed(s)}
                      className={`px-1.5 py-0.5 rounded border transition-all ${
                        speed === s 
                          ? "bg-[#00F2FE] text-[#0B0F19] border-[#00F2FE]" 
                          : "bg-transparent text-white border-gray-700 hover:border-gray-500"
                      }`}
                    >
                      {s}x
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Right Glass Dashboard Control Console */}
          <div className="w-full md:w-[480px] h-[55vh] md:h-full glass-panel border-t md:border-t-0 md:border-l border-gray-800 flex flex-col z-40 overflow-y-auto">
            
            {/* Header Telemetry Timer */}
            <div className="p-4 border-b border-gray-800 flex justify-between items-center bg-gray-950/30">
              <div>
                <h2 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
                  <Activity size={18} className="text-[#00F2FE]" />
                  GridPulse Operations
                </h2>
                <p className="text-[10px] font-mono text-[#8E9BB0] uppercase">Feeder telemetry station</p>
              </div>
              <div className="text-right">
                <div className="text-2xl font-mono font-bold text-[#00F2FE] tracking-widest glow-cyan">
                  {telemetry ? `${telemetry.hour.toString().padStart(2, '0')}:00` : '00:00'}
                </div>
                <span className="text-[9px] font-mono text-[#8A2BE2] uppercase">Diurnal Timeline</span>
              </div>
            </div>

            {/* KPI Metrics Dashboard Grid */}
            <div className="p-4 grid grid-cols-2 gap-3 border-b border-gray-800">
              <div className="bg-gray-950/40 border border-gray-800/80 p-3 rounded">
                <span className="text-[10px] font-mono text-[#8E9BB0] block mb-1">Clearing Rate (Pricing)</span>
                <span className="text-xl font-bold font-mono text-emerald-400">
                  {telemetry && telemetry.kpis.events_detected > 0
                    ? `${((telemetry.kpis.events_cleared_by_pricing / telemetry.kpis.events_detected) * 100).toFixed(0)}%`
                    : "100%"}
                </span>
                <span className="text-[9px] text-gray-500 block mt-1">
                  {telemetry ? `${telemetry.kpis.events_cleared_by_pricing}/${telemetry.kpis.events_detected} events` : "0/0"}
                </span>
              </div>

              <div className="bg-gray-950/40 border border-gray-800/80 p-3 rounded">
                <span className="text-[10px] font-mono text-[#8E9BB0] block mb-1">Min Bus Voltage</span>
                <span className={`text-xl font-bold font-mono ${
                  telemetry && telemetry.kpis.min_voltage_pu < 0.95 ? 'text-[#FF3B30]' : 'text-[#00F2FE]'
                }`}>
                  {telemetry ? `${telemetry.kpis.min_voltage_pu.toFixed(3)}` : "1.000"} <span className="text-[11px] font-normal text-gray-500">p.u.</span>
                </span>
                <span className="text-[9px] text-gray-500 block mt-1">Bound: [0.95, 1.05]</span>
              </div>

              <div className="bg-gray-950/40 border border-gray-800/80 p-3 rounded">
                <span className="text-[10px] font-mono text-[#8E9BB0] block mb-1">Total OPF Cost (VoLL)</span>
                <span className="text-md font-bold font-mono text-purple-300">
                  ₹{telemetry ? telemetry.kpis.total_opf_cost_rs.toLocaleString(undefined, {maximumFractionDigits:0}) : "0"}
                </span>
                <span className="text-[9px] text-gray-500 block mt-1">VoLL penalty included</span>
              </div>

              <div className="bg-gray-950/40 border border-gray-800/80 p-3 rounded">
                <span className="text-[10px] font-mono text-[#8E9BB0] block mb-1">Forced Shedding</span>
                <span className={`text-xl font-bold font-mono ${
                  telemetry && telemetry.kpis.mw_shed > 0.01 ? 'text-[#FF3B30] pulse-glow' : 'text-gray-400'
                }`}>
                  {telemetry ? `${telemetry.kpis.mw_shed.toFixed(2)}` : "0.00"} <span className="text-[11px] font-normal text-gray-500">MW</span>
                </span>
                <span className="text-[9px] text-gray-500 block mt-1">Pure physical OPF shed</span>
              </div>

              <div className="bg-gray-950/40 border border-gray-800/80 p-3 rounded">
                <span className="text-[10px] font-mono text-[#8E9BB0] block mb-1">Carbon Intensity</span>
                <span className="text-xl font-bold font-mono text-orange-400">
                  {telemetry ? `${telemetry.kpis.carbon_intensity.toFixed(0)}` : "650"} <span className="text-[11px] font-normal text-gray-500">g/kWh</span>
                </span>
                <span className="text-[9px] text-gray-500 block mt-1">Real-time emissions mix</span>
              </div>

              <div className="bg-gray-950/40 border border-gray-800/80 p-3 rounded">
                <span className="text-[10px] font-mono text-[#8E9BB0] block mb-1">Renewable Share</span>
                <span className="text-xl font-bold font-mono text-emerald-400">
                  {telemetry ? `${telemetry.kpis.renewable_share.toFixed(1)}%` : "0.0%"}
                </span>
                <span className="text-[9px] text-gray-500 block mt-1">
                  {telemetry ? `Solar:${telemetry.kpis.solar_mw.toFixed(1)}MW | Wind:${telemetry.kpis.wind_mw.toFixed(1)}MW` : "Solar: 0MW | Wind: 0MW"}
                </span>
              </div>
            </div>

            {/* Control Panel: Switch Manager Modes, Inject events */}
            <div className="p-4 border-b border-gray-800">
              <h3 className="text-xs font-mono text-[#8E9BB0] uppercase tracking-wider mb-3">Substation Coordinator Control</h3>
              
              <div className="flex gap-2 mb-4">
                {[
                  { id: "deterministic", label: "Deterministic" },
                  { id: "llm_advised", label: "LLM-Advised" },
                  { id: "llm", label: "Pure LLM" }
                ].map(m => (
                  <button
                    key={m.id}
                    onClick={() => triggerSetMode(m.id)}
                    className={`flex-1 py-2 text-xs font-mono rounded border transition-all ${
                      managerMode === m.id
                        ? "bg-[#8A2BE2] border-[#8A2BE2] text-white glow-violet"
                        : "bg-transparent border-gray-700 text-gray-400 hover:border-gray-500"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <div className="flex gap-2">
                <button
                  onClick={triggerForceCongestion}
                  disabled={telemetry?.active_event}
                  className="flex-1 py-2 px-3 bg-[#FF3B30]/10 hover:bg-[#FF3B30]/30 border border-[#FF3B30] text-[#FF3B30] text-xs font-mono font-medium rounded flex items-center justify-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  <Flame size={14} className={isForced ? "animate-bounce" : ""} />
                  FORCE CONGESTION (1.8x)
                </button>
                <button
                  onClick={triggerReset}
                  className="py-2 px-3 bg-transparent border border-gray-700 hover:border-gray-500 text-gray-400 text-xs font-mono rounded"
                  title="Reset Simulation"
                >
                  <RotateCcw size={14} />
                </button>
              </div>
            </div>

            {/* Interactive zone panel details (shows current selected zone) */}
            <div className="p-4 border-b border-gray-800 bg-[#8A2BE2]/5">
              <div className="flex justify-between items-center mb-3">
                <span className="text-xs font-mono text-[#8E9BB0] uppercase">Selected zone telemetry</span>
                <span className="text-xs font-mono font-bold text-[#8A2BE2] uppercase">Zone {activeZone + 1}</span>
              </div>
              
              {telemetry ? (
                (() => {
                  const z = telemetry.zones[activeZone];
                  return (
                    <div className="grid grid-cols-2 gap-4 text-xs font-mono">
                      <div>
                        <span className="text-gray-500 block">Demand MW:</span>
                        <span className="text-white font-medium">{z.demand_mw.toFixed(2)} MW</span>
                      </div>
                      <div>
                        <span className="text-gray-500 block">Price Multiplier:</span>
                        <span className={`font-bold ${z.tariff_multiplier > 1.01 ? 'text-[#8A2BE2]' : 'text-gray-400'}`}>
                          {z.tariff_multiplier.toFixed(2)}x
                        </span>
                      </div>
                      <div>
                        <span className="text-gray-500 block">Tariff Rate:</span>
                        <span className="text-white font-medium">₹{(z.tariff_multiplier * 8.0).toFixed(2)} / kWh</span>
                      </div>
                      <div>
                        <span className="text-gray-500 block">Target Reduction:</span>
                        <span className={`font-medium ${z.target_reduction_mw > 0 ? 'text-[#FFB300]' : 'text-gray-400'}`}>
                          {z.target_reduction_mw.toFixed(2)} MW
                        </span>
                      </div>
                      <div>
                        <span className="text-gray-500 block">Elasticity EMA:</span>
                        <span className="text-[#00F2FE]">{z.elasticity_ema.toFixed(3)}</span>
                      </div>
                      <div>
                        <span className="text-gray-500 block">Pricing Compliance:</span>
                        <span className="text-emerald-400">{(z.compliance_avg * 100).toFixed(0)}%</span>
                      </div>
                    </div>
                  );
                })()
              ) : (
                <div className="text-xs text-gray-500 font-mono">No telemetry loaded.</div>
              )}
            </div>

            {/* AI Log Dispatcher Feed */}
            <div className="p-4 border-b border-gray-800 flex-grow flex flex-col min-h-[160px] max-h-[220px]">
              <span className="text-[10px] font-mono text-[#8E9BB0] uppercase block mb-2">Live AI Advisor Event Logs</span>
              <div className="flex-grow border border-gray-800/80 bg-black/30 rounded p-2 overflow-y-auto text-[10px] font-mono flex flex-col gap-1.5">
                {telemetry?.ai_logs && telemetry.ai_logs.length > 0 ? (
                  telemetry.ai_logs.map((log, lIdx) => (
                    <div key={lIdx} className="border-b border-gray-900 pb-1 mb-1">
                      <span className="text-gray-600">[{log.timestamp}]</span>{" "}
                      <span className={`font-bold ${
                        log.type === 'ALERT' ? 'text-[#FF3B30]' : log.type === 'SUCCESS' ? 'text-emerald-400' : 'text-purple-300'
                      }`}>
                        {log.type}:
                      </span>{" "}
                      <span className="text-gray-300">{log.message}</span>
                    </div>
                  ))
                ) : (
                  <div className="text-gray-600 italic">No events or adjustments logged. Grid nominal.</div>
                )}
                <div ref={logsEndRef} />
              </div>
            </div>

            {/* Grid Copilot Q&A Dock */}
            <div className="p-4 border-b border-gray-800">
              <span className="text-[10px] font-mono text-purple-300 uppercase block mb-2 tracking-widest">Grid Copilot Terminal</span>
              <div className="flex gap-2 mb-2">
                <input
                  type="text"
                  placeholder="Ask copilot about current grid state..."
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && askCopilot()}
                  className="flex-grow bg-black/40 border border-gray-800 px-3 py-1.5 text-xs font-mono rounded text-white placeholder-gray-600 focus:outline-none focus:border-[#8A2BE2]"
                />
                <button
                  onClick={askCopilot}
                  disabled={copilotLoading}
                  className="px-3 bg-[#8A2BE2]/20 border border-[#8A2BE2]/50 hover:bg-[#8A2BE2]/40 rounded text-purple-300 text-xs font-mono"
                >
                  {copilotLoading ? "..." : <Send size={12} />}
                </button>
              </div>
              {copilotAnswer && (
                <div className="border border-purple-900/30 bg-[#8A2BE2]/5 rounded p-2.5 text-xs font-mono text-purple-200 mt-2 max-h-[120px] overflow-y-auto leading-relaxed">
                  {copilotAnswer}
                </div>
              )}
            </div>

            {/* Operator Report & Consumer Alert Panel */}
            <div className="p-4 border-b border-gray-800 grid grid-cols-2 gap-3">
              <div>
                <button
                  onClick={fetchReport}
                  disabled={reportLoading}
                  className="w-full py-2 bg-gray-950/60 border border-gray-800 hover:border-[#8E9BB0]/30 rounded text-[11px] font-mono text-[#8E9BB0] flex items-center justify-center gap-1.5"
                >
                  <BookOpen size={12} />
                  {reportLoading ? "Generating..." : "Operator Report"}
                </button>
              </div>
              <div className="flex gap-1.5">
                <select
                  value={notifyLang}
                  onChange={(e) => setNotifyLang(e.target.value)}
                  className="bg-black/40 border border-gray-800 text-[11px] font-mono px-1.5 rounded text-[#8E9BB0]"
                >
                  <option value="en">EN</option>
                  <option value="hindi">HI</option>
                  <option value="telugu">TE</option>
                </select>
                <button
                  onClick={fetchNotification}
                  disabled={notifyLoading}
                  className="flex-grow py-2 bg-gray-950/60 border border-gray-800 hover:border-[#8E9BB0]/30 rounded text-[11px] font-mono text-[#8E9BB0] flex items-center justify-center gap-1"
                >
                  <Globe size={12} />
                  {notifyLoading ? "Fetching..." : "Consumer Alert"}
                </button>
              </div>
            </div>
            
            {/* Display report or notifications if fetched */}
            {(incidentReport || notification) && (
              <div className="p-4 bg-gray-950/40 border-t border-gray-800 text-xs font-mono leading-relaxed">
                {incidentReport && (
                  <div className="mb-4">
                    <span className="text-[#8E9BB0] uppercase text-[10px] block mb-1">INCIDENT REPORT BRIEF</span>
                    <div className="text-gray-300 bg-black/20 p-2.5 rounded border border-gray-800">
                      {incidentReport}
                    </div>
                  </div>
                )}
                {notification && (
                  <div>
                    <span className="text-[#8E9BB0] uppercase text-[10px] block mb-1">CONSUMER NOTIFICATION ALERT</span>
                    <div className="text-purple-300 bg-purple-950/20 p-2.5 rounded border border-purple-900/20">
                      {notification}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
