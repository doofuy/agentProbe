import uvicorn

from agentprobe.api.app import create_app
from agentprobe.config import load_settings

app = create_app()

if __name__ == "__main__":
    cfg = load_settings()
    uvicorn.run("agentprobe.main:app", host=cfg.host, port=cfg.port, reload=False)
