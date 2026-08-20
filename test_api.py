import requests
import json

# Create a dummy audio file
with open("dummy.webm", "wb") as f:
    f.write(b"dummy audio data")

url = "http://localhost:8000/api/voice-query"
files = {'file': open('dummy.webm', 'rb')}

print("Sending request to backend...")
response = requests.post(url, files=files)

print(f"Status Code: {response.status_code}")
if response.status_code == 200:
    data = response.json()
    print(json.dumps(data, indent=2))
else:
    print(response.text)
