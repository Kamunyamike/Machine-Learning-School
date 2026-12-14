"""Multi-provider AI gateway: the only route from ML Mentor AI to an AI provider.

See gateway.py for the flow and provider_factory.py for the modes (default OFFLINE_ONLY).
"""

from services.ai_gateway.gateway import Gateway, GatewayResponse, ModeState, gateway
from services.ai_gateway.provider_base import GenerateRequest

__all__ = ["Gateway", "GatewayResponse", "GenerateRequest", "ModeState", "gateway"]
