import cv2 # OpenCV 라이브러리 불러오기

def main():
    camera = cv2.VideoCapture(-1) # 연결된 웹캠 자동 탐지 후 열기 -1: 자동 선택
    camera.set(3, 640) # 카메라 가로 해상도를 640픽셀로 설정 속성 ID 3 = 가로
    camera.set(4, 480) # 카메라 세로 해상도를 480픽셀로 설정 속성 ID 4 = 세로
    
    xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    # OpenCV 내장 Haar Cascade 모델 파일 경로 지정 정면 얼굴 인식용 사전 학습 모델
    face_cascade = cv2.CascadeClassifier(xml)
    # 지정한 XML 파일을 불러와 얼굴 탐지 분류기 Classifier 객체 생성
    
    while camera.isOpened(): # 카메라가 정상적으로 열려 있는 동안 반복
        ret, image = camera.read() # 카메라에서 프레임 이미지 한 장 읽기
        if not ret:
            break
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 컬러 이미지 BGR 3채널 을 흑백 1채널 으로 변환 → 연산량 감소, 탐지 정확도 향상
        
        faces = face_cascade.detectMultiScale(gray, 1.05, 5)
        # 흑백 이미지에서 얼굴 탐지
        # 1.05: 탐지 윈도우를 단계마다 5%씩 확대하며 스캔 scaleFactor
        # 5: 최소 5번 이상 탐지된 영역만 얼굴로 확정 minNeighbors, 오탐지 방지
        # 반환값: 탐지된 얼굴 영역의 좌표 리스트 [x, y, w, h], ...
        
        print("faces detected Number: " + str(len(faces)))
        # 현재 프레임에서 탐지된 얼굴 수를 터미널에 출력
        
        if len(faces): # 탐지된 얼굴이 1개 이상이면
            for x, y, w, h in faces: # 탐지된 얼굴 영역 좌표를 하나씩 순회
                cv2.rectangle(image, # 원본 컬러 이미지에
                              [x, y], # 좌상단 좌표
                              [x+w, y+h], # 우하단 좌표
                              [0, 255, 0], # 사각형 색상 초록색
                              3) # 선 두께 3픽셀
                              
        cv2.imshow('result', image) # 사각형이 그려진 이미지를 'result' 창에 출력
        
        if cv2.waitKey(1) == ord('q'): # 1ms 동안 키 입력 대기, 'q' 키를 누르면
            break # 반복문 종료
            
    cv2.destroyAllWindows() # 열려 있는 모든 OpenCV 창 닫기

if __name__ == '__main__':
    main()