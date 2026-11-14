# Agent HSE — Agent intelligent de sécurité industrielle

Projet du module *Développement et déploiement d'applications intelligentes* — EMSI 5IIR, groupe G3.

Détection du port des EPI et des situations à risque par vision (YOLOv8), analyse des rapports d'incidents (LLM),
agent LangGraph qui alerte et propose des actions préventives. Déploiement Docker, MLflow, CI/CD.

## Structure
- `services/vision` : détection, suivi, zones, floutage
- `services/agent` : agent LangGraph et ses outils
- `services/api` : API FastAPI (REST + WebSocket)
- `services/dashboard` : tableau de bord Streamlit
- `data/` : données (versionnées avec DVC)
- `configs/` : zones, règles, seuils
