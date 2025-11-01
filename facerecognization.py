import cv2

face_capture = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

capture_video = cv2.VideoCapture(0)

while True:
    success, video_read = capture_video.read()
    if not success:
        break

    color = cv2.cvtColor(video_read, cv2.COLOR_BGR2GRAY)
  #  color = cv2.equalizeHist(color)  # <-- added for better lighting balance

    faces = face_capture.detectMultiScale(
        color,
        scaleFactor=1.05,   # smaller steps → more accurate
        minNeighbors=5,    # stricter → fewer false detections
        minSize=(50, 50) # ignore small bright spots like bulbs
    )

    for (x, y, width, height) in faces:
        cv2.rectangle(video_read, (x, y), (x + width, y + height), (250, 0, 0), 2)

    cv2.imshow("Live Video", video_read)
    if cv2.waitKey(5) == ord("a"):
        break

capture_video.release()
cv2.destroyAllWindows()
