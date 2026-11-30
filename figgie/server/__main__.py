"""启动：python -m figgie.server，然后打开 http://localhost:8000"""
import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    port = int(os.environ.get("FIGGIE_PORT", "8000"))
    print(f"Figgie 已启动: http://localhost:{port}")
    uvicorn.run(create_app(), host="127.0.0.1", port=port)
