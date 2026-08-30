import numpy as np
import joblib


# ==========================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ==========================================

MODEL_PATH = "factory_failure_model.pkl"

model = joblib.load(MODEL_PATH)


# ==========================================
# AGENT 1: COMPUTER VISION AGENT
# ==========================================

class VisionAgent:

    def analyze_product_image(self):

        # Temporary demo response.
        # Actual image model will be added in the Vision stage.

        return {
            "agent": "Vision Agent",
            "status": "Image analysis pending",
            "severity": "Unknown",
            "confidence": 0.0
        }


# ==========================================
# AGENT 2: PREDICTIVE MAINTENANCE AGENT
# ==========================================

class PredictiveMaintenanceAgent:

    def analyze_telemetry(
        self,
        temp,
        vibration,
        pressure=50.0,
        machine_age=5
    ):

        # Prepare machine data for the trained ML model

        features = np.array([
            [
                temp,
                vibration,
                pressure,
                machine_age
            ]
        ])

        # Get failure probability from ML model

        probabilities = model.predict_proba(features)[0]

        failure_probability = float(probabilities[1])

        # Determine machine health

        if failure_probability >= 0.70:
            health = "Critical"

        elif failure_probability >= 0.40:
            health = "Warning"

        else:
            health = "Stable"

        # Generate forecast

        if health == "Critical":
            forecast = "High probability of machine failure"
        elif health == "Warning":
            forecast = "Potential machine degradation detected"
        else:
            forecast = "Machine operating within predicted safe range"

        return {
            "agent": "Predictive Maintenance Agent",
            "machine_health": health,
            "failure_probability": round(failure_probability, 2),
            "forecast": forecast,
            "model": "Random Forest"
        }


# ==========================================
# AGENT 3: KNOWLEDGE / SOP AGENT
# ==========================================

class KnowledgeAgent:

    def retrieve_sop(self, condition):

        if condition == "Critical":

            return {
                "agent": "Knowledge Agent",
                "procedure": (
                    "Inspect machine immediately, "
                    "check bearing lubrication and cooling system, "
                    "and schedule maintenance before continued operation."
                ),
                "source": "Factory Operations Manual - Maintenance SOP"
            }

        elif condition == "Warning":

            return {
                "agent": "Knowledge Agent",
                "procedure": (
                    "Increase machine monitoring frequency "
                    "and perform a preventive inspection."
                ),
                "source": "Factory Operations Manual - Preventive Maintenance SOP"
            }

        else:

            return {
                "agent": "Knowledge Agent",
                "procedure": (
                    "Continue normal operation and maintain "
                    "the scheduled inspection cycle."
                ),
                "source": "Factory Operations Manual - Standard Inspection SOP"
            }


# ==========================================
# MULTI-AGENT SYSTEM
# ==========================================

def run_multi_agent_system(temp, vibration):

    # Create agents

    vision_agent = VisionAgent()
    predictive_agent = PredictiveMaintenanceAgent()
    knowledge_agent = KnowledgeAgent()

    # Agent 1

    vision_output = vision_agent.analyze_product_image()

    # Agent 2
    # Using actual trained ML model

    predictive_output = predictive_agent.analyze_telemetry(
        temp=temp,
        vibration=vibration
    )

    # Agent 3
    # Uses the ML agent's machine-health result

    knowledge_output = knowledge_agent.retrieve_sop(
        predictive_output["machine_health"]
    )

    # Return combined results

    return {
        "vision": vision_output,
        "predictive": predictive_output,
        "knowledge": knowledge_output
    }