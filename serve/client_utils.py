import base64
import requests

def push_keys(url: str, pub: bytes, rel: bytes, gks: list[bytes]) -> str:
    payload = {
        "pub":    base64.b64encode(pub).decode(),
        "rel":    base64.b64encode(rel).decode(),
        "gks":    [base64.b64encode(gk).decode() for gk in gks],
    }
    # resp = requests.post("http://localhost:8080/pets/keys", json=payload)
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()

    keyid = data["keyid"]
    return keyid

def push_inputs(url: str, cts: list[bytes]) -> str:
    payload = {
        "inputs": [base64.b64encode(inp).decode() for inp in cts],
    }
    # resp = requests.post("http://localhost:8080/pets/input", json=payload)
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()

    inpid = data["inpid"]
    return inpid

def get_latent_output(url: str, keyid: str, inpid: str) -> tuple[bytes, float]:
    payload = {
        "keyid": keyid,
        "inpid": inpid,
    }
    # resp = requests.post("http://localhost:8080/pets/eval", json=payload)
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()

    out_cipher = base64.b64decode(data["output"])
    runtime   = data["runtime"]
    return out_cipher, runtime