import os
import json
import time
import yaml
import re
import numpy as np

class GridAILayer:
    def __init__(self, config_path=None, use_cache=True, cache_path="llm_cache.json"):
        if config_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(base_dir, "config.yaml")
            
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.use_cache = use_cache
        self.cache_path = cache_path
        self.cache = {}
        
        # Load cache
        if self.use_cache and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}
                
        # Initialize Anthropic client
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        self.offline_mode = (os.getenv("NO_API") == "1") or not self.api_key
        
        if not self.offline_mode:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=self.api_key)
                self.model = "claude-3-5-sonnet-20241022"  # standard claude-3.5-sonnet model
            except ImportError:
                self.offline_mode = True
                self.client = None
        else:
            self.client = None
            
    def _save_cache(self):
        if self.use_cache:
            try:
                with open(self.cache_path, "w", encoding="utf-8") as f:
                    json.dump(self.cache, f, indent=2)
            except Exception:
                pass
                
    def _get_cache_key(self, prompt, system_prompt):
        return f"{system_prompt or ''}||{prompt}"
        
    def query_claude(self, prompt, system_prompt=None, expected_json=False):
        """Query Anthropic Claude with retries, caching, and fallback."""
        cache_key = self._get_cache_key(prompt, system_prompt)
        
        # Check cache
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]
            
        if self.offline_mode:
            # Fallback canned responses
            response = self._get_offline_canned_response(prompt, expected_json)
            if self.use_cache:
                self.cache[cache_key] = response
                self._save_cache()
            return response
            
        # API execution with retries
        for attempt in range(3):
            try:
                message = self.client.messages.create(
                    model=self.model,
                    max_tokens=1000,
                    system=system_prompt if system_prompt else "You are GridPulse Advisor, a senior grid operations expert.",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2
                )
                response_text = message.content[0].text
                
                # If expected JSON, verify it is parsable
                if expected_json:
                    # Clean response text from possible markdown wraps
                    clean_text = response_text.strip()
                    if clean_text.startswith("```json"):
                        clean_text = clean_text[7:]
                    if clean_text.endswith("```"):
                        clean_text = clean_text[:-3]
                    clean_text = clean_text.strip()
                    json.loads(clean_text)  # validate parsing
                    response_text = clean_text
                    
                if self.use_cache:
                    self.cache[cache_key] = response_text
                    self._save_cache()
                return response_text
            except Exception as e:
                print(f"Claude API call failed (Attempt {attempt+1}/3): {e}")
                time.sleep(1)
                
        # Final API fallback to offline canned response on persistent failure
        print("API failures persisted. Falling back to offline template.")
        return self._get_offline_canned_response(prompt, expected_json)
        
    def _get_offline_canned_response(self, prompt, expected_json):
        if expected_json:
            if "compliance_history" in prompt:
                # LLM Advisor Manager response
                return json.dumps({
                    "adjustments": {
                        "zone_1": 1.05,
                        "zone_2": 0.95,
                        "zone_3": 1.10,
                        "zone_4": 0.90,
                        "zone_5": 1.00,
                        "zone_6": 1.05,
                        "zone_7": 0.95,
                        "zone_8": 1.00
                    },
                    "reason": "Adjusted deterministic reduction targets by +/-10% to prioritize hospitals (Zone 1) and shift loads towards higher elasticity EV hubs (Zone 8)."
                })
            elif "excess_flow_mw" in prompt or "allocate targets" in prompt.lower():
                # LLM Manager alone response
                return json.dumps({
                    "allocations": {
                        "zone_1": 0.05,
                        "zone_2": 0.15,
                        "zone_3": 0.20,
                        "zone_4": 0.35,
                        "zone_5": 0.25,
                        "zone_6": 0.30,
                        "zone_7": 0.25,
                        "zone_8": 0.30
                    },
                    "reason": "Curtailed commercial offices (Zone 4) and EV charging hubs (Zone 8) to their limit while protecting hospital critical demand."
                })
            else:
                return json.dumps({"status": "ok", "message": "Standard offline JSON fallback"})
        else:
            # Report or notification or copilot
            if "report" in prompt.lower() or "incident" in prompt.lower():
                return "Incident Report: Line 12 loading peaked at 98.4% due to localized commercial demand surge in Zone 4. Action: Manager dispatched PTDF-weighted tariff adjustments, raising Zone 4 and 6 multipliers to 2.4x. Outcome: Load response cleared flow to 92.1% in 2 steps, avoiding OPF curtailment. Lesson: High-elasticity residential sectors respond faster to early pricing signals than commercial hubs."
            elif "notify" in prompt.lower() or "notification" in prompt.lower() or "consumer" in prompt.lower():
                if "telugu" in prompt.lower():
                    return "గ్రిడ్‌పై అధిక విద్యుత్ డిమాండ్ ఉన్నందున, దయచేసి రాబోయే 2 గంటల పాటు వాషింగ్ మెషీన్లు, గీజర్లు వంటి ఎక్కువ విద్యుత్ వాడే పరికరాలను ఉపయోగించకండి. సహకరించినందుకు ధన్యవాదాలు."
                elif "hindi" in prompt.lower():
                    return "ग्रिड पर भारी लोड के कारण, कृपया अगले 2 घंटों के लिए वाशिंग मशीन और गीजर जैसे भारी बिजली के उपकरणों का उपयोग न करें। सहयोग के लिए धन्यवाद।"
                else:
                    return "Grid Alert: We are experiencing peak demand in your zone. Please postpone running heavy appliances like washing machines and EV chargers until 8:00 PM to help stabilize the network."
            else:
                # Copilot Q&A
                return "Grid Copilot Status: The IEEE 33-bus grid is currently operating within stable parameters. Voltages range from 0.962 p.u. to 1.012 p.u. Line 12 loading is elevated at 88.5%, but no immediate tariff adjustments are required. The active manager mode is set to deterministic."

    def get_llm_advisor_adjustments(self, congestion_event, ptdf_ranking, compliance_history):
        """
        LLM-Advisor Manager: Bounded to +/-25% of deterministic targets.
        """
        system_prompt = (
            "You are the GridPulse AI Advisor. You modify the target reduction ratios computed "
            "by a deterministic algorithm to improve grid compliance. You must output a JSON "
            "object with 'adjustments' (mapping each zone_1..zone_8 to a multiplier in [0.75, 1.25]) "
            "and a 'reason' explaining your choice."
        )
        prompt = (
            f"Active Congestion Event: {json.dumps(congestion_event)}\n"
            f"PTDF Sensitivity Ranking: {json.dumps(ptdf_ranking)}\n"
            f"Zone Compliance History: {json.dumps(compliance_history)}\n\n"
            "Respond in strict JSON conforming to this schema:\n"
            '{"adjustments": {"zone_1": 1.0, ...}, "reason": "Reason for adjustments"}'
        )
        
        response_text = self.query_claude(prompt, system_prompt, expected_json=True)
        
        try:
            data = json.loads(response_text)
            adjustments = data.get("adjustments", {})
            reason = data.get("reason", "No reason provided.")
            
            # Enforce safety bounds [0.75, 1.25]
            valid_adjustments = {}
            for agent in [f"zone_{i+1}" for i in range(8)]:
                val = float(adjustments.get(agent, 1.0))
                clipped_val = float(np.clip(val, 0.75, 1.25))
                valid_adjustments[agent] = clipped_val
                
            return valid_adjustments, reason
        except Exception as e:
            # Fallback to 1.0 multipliers
            print(f"Error parsing LLM Advisor output, falling back to deterministic: {e}")
            return {f"zone_{i+1}": 1.0 for i in range(8)}, "Fallback due to parse error."

    def get_llm_manager_allocation(self, zones_data, excess_flow_mw):
        """
        LLM-Manager baseline mode: Claude alone allocates target MW reductions.
        """
        system_prompt = (
            "You are the GridPulse AI Manager. You allocate target active power reductions (in MW) "
            "directly to 8 zones (zone_1..zone_8) to clear line congestion. You must return a JSON "
            "object with 'allocations' mapping each zone to its MW reduction target, and a 'reason'."
        )
        prompt = (
            f"Total Excess Flow to curtail: {excess_flow_mw} MW.\n"
            f"Active Zone Demands and sensitivities: {json.dumps(zones_data)}\n\n"
            "Allocate the MW reduction targets to zones. Respond in strict JSON:\n"
            '{"allocations": {"zone_1": 0.05, ...}, "reason": "reason details"}'
        )
        
        response_text = self.query_claude(prompt, system_prompt, expected_json=True)
        
        try:
            data = json.loads(response_text)
            allocations = data.get("allocations", {})
            reason = data.get("reason", "No reason provided.")
            
            valid_allocations = {}
            for i, agent in enumerate([f"zone_{i+1}" for i in range(8)]):
                val = float(allocations.get(agent, 0.0))
                # Clamp between 0 and 35% of current zone demand
                zone_demand = zones_data[i]["demand"]
                clipped = float(np.clip(val, 0.0, 0.35 * zone_demand))
                valid_allocations[agent] = clipped
                
            return valid_allocations, reason
        except Exception as e:
            print(f"Error parsing LLM Manager output: {e}")
            return {f"zone_{i+1}": 0.0 for i in range(8)}, "Fallback due to parse error."

    def generate_operator_report(self, event_details):
        """Incident report in operator-speak, <= 120 words."""
        prompt = f"Write a senior grid operator briefing report for this incident details: {json.dumps(event_details)}. Follow the structure: Cause -> Action -> Outcome -> Lesson. Keep it concise, professional, under 120 words, and free of unnecessary jargon."
        return self.query_claude(prompt)

    def generate_consumer_notification(self, event_details, lang="en"):
        """Warm, practical notification with translation hooks."""
        prompt = f"Write a warm and practical consumer utility alert based on these event details: {json.dumps(event_details)}. Advise what's happening, what heavy appliances to postpone, and when it ends. Language: {lang}."
        return self.query_claude(prompt)

    def grid_copilot_q_a(self, sim_state, question):
        """Grid copilot Q&A over live simulation state."""
        system_prompt = (
            "You are the GridPulse Copilot, a helpful AI operating assistant in the power grid control room. "
            "You answer natural language queries based on the current live telemetry state of the IEEE 33-bus system."
        )
        prompt = f"Live Grid Telemetry State:\n{json.dumps(sim_state)}\n\nUser Question: {question}"
        return self.query_claude(prompt, system_prompt)
