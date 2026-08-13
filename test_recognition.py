import requests, base64, cv2
 
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

_, buf = cv2.imencode('.jpg', frame)
b64 = base64.b64encode(buf).decode()

res = requests.post('http://127.0.0.1:5000/api/recognition/identify', 
    json={"image_base64": f"data:image/jpeg;base64,{b64}"})
print(res.json())