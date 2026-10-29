import requests

url = "http://127.0.0.1:8000/predict"

for msg in [
    "Hey man, u free for lunch?",
    "WINNER! Call 09061701461 to claim £500 cash!",
]:
  response = requests.post(url, json={"text": msg})
  print(f"Input: {msg}\nOutput: {response.json()}\n")
