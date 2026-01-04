import cv2
import numpy as np

def detect_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    return edges

def region_of_interest(edges):
    height, width = edges.shape
    mask = np.zeros_like(edges)
    
    polygon = np.array([[
        (0, height),
        (width, height),
        (int(0.5 * width), int(0.6 * height))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    return masked_edges

def detect_lines(masked_edges):
    return cv2.HoughLinesP(
        masked_edges,
        rho=2,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=40,
        maxLineGap=120
    )

def draw_lines(frame, lines):
    line_image = np.zeros_like(frame)
    
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 6)
    
    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

def process_uploaded_video(video_file):
    cap = cv2.VideoCapture(video_file)

    if not cap.isOpened():
        print("Error: Cannot open video.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        edges = detect_edges(frame)
        cropped = region_of_interest(edges)
        lines = detect_lines(cropped)
        output = draw_lines(frame, lines)

        cv2.imshow("Lane Detection Output", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ⭐ RUN THIS WITH YOUR UPLOADED VIDEO
process_uploaded_video("C:\\Users\\dnnai\\Downloads\\solidWhiteRight.mp4")
