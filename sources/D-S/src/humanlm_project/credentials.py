"""The project .env is the sole runtime credential source; never log values."""
import os
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
CREDENTIAL_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN", "OPENROUTER_API_KEY", "WANDB_API_KEY", "WANDB_TOKEN", "WANDB_ENTITY", "WANDB_PROJECT", "WANDB_BASE_URL", "WANDB_MODE", "RUNPOD_API_KEY", "RUNPOD_SSH_HOST", "RUNPOD_SSH_PORT", "RUNPOD_SSH_USER", "RUNPOD_SSH_KEY_PATH", "RUNPOD_BACKUP_DIR")

def project_environment(root=ROOT, required=()):
    values = dotenv_values(Path(root) / ".env", interpolate=False)
    env = dict(os.environ)
    for key in (*CREDENTIAL_KEYS, "MODAL_CONFIG_PATH", "MODAL_PROFILE"):
        env.pop(key, None)
    env.update({k: v for k, v in values.items() if v is not None and v != ""})
    if values.get("WANDB_TOKEN") and not values.get("WANDB_API_KEY"):
        env["WANDB_API_KEY"] = values["WANDB_TOKEN"]
    missing = [key for key in required if not env.get(key) or not (values.get(key) or (key=="WANDB_API_KEY" and values.get("WANDB_TOKEN")))]
    if missing:
        raise RuntimeError("Missing project .env credentials: " + ", ".join(missing))
    # Prevent Modal from consulting Windows/WSL global credential files.
    env["MODAL_CONFIG_PATH"] = "/dev/null"
    return env

def load_project_env(root=ROOT, required=()):
    env = project_environment(root, required)
    for key in (*CREDENTIAL_KEYS, "MODAL_CONFIG_PATH", "MODAL_PROFILE"):
        os.environ.pop(key, None)
    os.environ.update(env)
    return env
