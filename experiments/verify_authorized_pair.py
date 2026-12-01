"""Send a locally supplied, authorized card/selfie pair to the local API.

The script does not discover, download, copy, or retain images. It only reads
the two paths explicitly supplied for the duration of the HTTP request.
"""

from __future__ import annotations

import argparse
from getpass import getpass
from pathlib import Path
import sys

import requests


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path, help="path to an authorized document image")
    parser.add_argument("selfie", type=Path, help="path to an authorized selfie image")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="local FastAPI base URL")
    args = parser.parse_args()

    for label, path in (("card", args.card), ("selfie", args.selfie)):
        if not path.is_file():
            parser.error(f"{label}: le fichier indiqué n'existe pas ou n'est pas un fichier.")
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            parser.error(f"{label}: seuls JPEG et PNG sont acceptés.")

    email = input("Adresse e-mail du compte local: ").strip()
    password = getpass("Mot de passe: ")
    base = args.api.rstrip("/")
    try:
        login = requests.post(
            f"{base}/auth/login",
            json={"email": email, "password": password},
            timeout=15,
        )
        if login.status_code != 200:
            print(f"Connexion refusée (HTTP {login.status_code}).")
            return 1
        token = login.json().get("access_token")
        if not token:
            print("Réponse de connexion invalide.")
            return 1

        with args.card.open("rb") as card_file, args.selfie.open("rb") as selfie_file:
            response = requests.post(
                f"{base}/verify",
                headers={"Authorization": f"Bearer {token}"},
                files={
                    "card": (args.card.name, card_file),
                    "selfie": (args.selfie.name, selfie_file),
                },
                timeout=(10, 180),
            )
        try:
            result = response.json()
        except ValueError:
            result = {"status": "ERROR", "reason": "Réponse JSON invalide."}
        result.pop("card_face_preview_jpeg_base64", None)
        result.pop("selfie_face_preview_jpeg_base64", None)
        print(f"HTTP {response.status_code}")
        for field in (
            "status", "code", "reason", "model", "cosine_similarity",
            "cosine_distance", "threshold_used", "threshold_calibrated",
            "card_face_detection", "selfie_face_detection",
        ):
            if field in result:
                print(f"{field}: {result[field]}")
        return 0 if response.ok else 1
    except requests.Timeout:
        print("Délai dépassé pendant la communication avec l'API locale.")
        return 1
    except requests.RequestException:
        print("API locale inaccessible; vérifiez son démarrage sur l'adresse configurée.")
        return 1
    finally:
        password = ""


if __name__ == "__main__":
    sys.exit(main())
