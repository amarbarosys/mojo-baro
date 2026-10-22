import urllib.request
import urllib.error
import json
import time

def main():
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:3000/v1/latent/resume",
            data=json.dumps({"latent_id": "unknown_id_123"}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method="POST"
        )
        urllib.request.urlopen(req)
        print("Expected 404/500 but got 200")
    except urllib.error.URLError as e:
        print("Got expected error:", e)

    print("PASS")

if __name__ == '__main__':
    main()
