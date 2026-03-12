# ComVision 02주차 실습
# OpenCV 실습 과제

## 0201. 체크보드 기반 카메라 캘리브레이션
- **설명**:
  - 이미지에서 체크보드 코너 검출
  - 실제 좌표와 이미지 좌표의 대응 관계를 이용하여 카메라 파라미터 추정
  - 체크보드 패턴이 촬영된 여러 장의 이미지를 이용하여 카메라 내부 행렬과 왜곡 계수를 계산하여 왜곡 보정
- **요구사항**:
  - 모든 이미지에서 체크보드 코너 검출
  - 체크보드의 실제 좌표와 이미지에서 찾은 코너 좌표를 구성
  - cv2.calibrateCamera()를 사용하여 카메라 내부 행렬 k와 왜곡 계수를 구함
  - cv2.undistort()를 사용하여 왜곡 보정한 결과를 시각
- **코드**
  ```python
  import cv2          
  import numpy as np  
  import glob         
  from pathlib import Path 

  # 결과 이미지를 저장할 출력 폴더 생성
  output_dir = Path("./outputs")
  output_dir.mkdir(parents=True, exist_ok=True)

  # 체크보드 내부 코너 개수 (가로 9개, 세로 6개)
  CHECKERBOARD = (9, 6)

  # 체크보드 한 칸의 실제 물리적 크기 (단위: mm)
  square_size = 25.0

  # 서브픽셀 정밀화 종료 조건
  # EPS: 정확도가 0.001 이하가 되면 종료 / MAX_ITER: 최대 30번 반복 후 종료
  criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

  # 3D 실제 좌표 템플릿 생성 (Z=0 평면 위에 체크보드가 놓인다고 가정)
  # 코너 수(9x6=54)개의 3D 좌표를 0으로 초기화, 타입은 float32
  objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)

  # X, Y 좌표를 격자 인덱스로 채운 뒤 실제 크기(mm)를 곱해 물리 좌표로 변환
  # mgrid으로 0~8, 0~5 격자 생성 → T로 전치 → (54, 2) 형태로 reshape
  objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
  objp *= square_size  # 픽셀 인덱스 → mm 단위 실제 좌표 (예: 0, 25, 50, ...)

  # 모든 이미지에서 수집한 3D 실제 좌표 목록 (캘리브레이션 입력)
  objpoints = []
  # 모든 이미지에서 수집한 2D 이미지 좌표 목록 (캘리브레이션 입력)
  imgpoints = []

  # calibration_images 폴더 내 left로 시작하는 jpg 파일 경로 모두 수집
  images = glob.glob("images/calibration_images/left*.jpg")

  # 이미지 해상도 저장용 변수 초기화 (캘리브레이션 함수에 필요)
  img_size = None

  # -----------------------------
  # 1. 체크보드 코너 검출
  # -----------------------------
  for fname in images:  # 수집된 이미지 경로를 하나씩 순회
      img = cv2.imread(fname)                          # 이미지 파일을 BGR 컬러로 로드
      gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)     # 그레이스케일 변환 (코너 검출은 흑백 이미지 사용)
      img_size = gray.shape[::-1]                      # (height, width) → (width, height) 순서로 변환

      # 체크보드 코너 검출 시도
      # ret: 성공 여부(True/False), corners: 검출된 코너 좌표 배열
      ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

      if ret:  # 코너 검출 성공 시
          # 서브픽셀 정밀화: 픽셀 단위 코너 좌표를 소수점 수준으로 정밀하게 보정
          # (11, 11): 탐색 윈도우 크기, (-1, -1): 데드존 없음
          corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

          objpoints.append(objp.copy())       # 이 이미지의 3D 실제 좌표 추가
          imgpoints.append(corners_refined)   # 이 이미지의 정밀화된 2D 코너 좌표 추가
          print(f"[OK]   {fname}")            # 성공 로그 출력
      else:  # 코너 검출 실패 시
          print(f"[FAIL] {fname} - 코너 검출 실패, 제외")  # 실패 로그 출력 후 해당 이미지 건너뜀

  # -----------------------------
  # 2. 카메라 캘리브레이션
  # -----------------------------
  # 3D-2D 대응 좌표 쌍을 이용해 카메라 내부 파라미터 계산
  # ret  : RMS 재투영 오차 (낮을수록 정확, 보통 1.0 이하가 양호)
  # K    : 카메라 내부 행렬 (3x3) — focal length, principal point 포함
  # dist : 왜곡 계수 [k1, k2, p1, p2, k3]
  # rvecs: 각 이미지별 회전 벡터
  # tvecs: 각 이미지별 평행이동 벡터 
  ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
      objpoints,  # 3D 실제 좌표 목록
      imgpoints,  # 2D 이미지 좌표 목록
      img_size,   # 이미지 해상도 (width, height)
      None,       # 초기 카메라 행렬 (None: 자동 추정)
      None        # 초기 왜곡 계수 (None: 자동 추정)
  )
  
  # 카메라 내부 행렬 출력
  # K[0,0]=fx, K[1,1]=fy : 픽셀 단위 focal length (카메라 배율)
  # K[0,2]=cx, K[1,2]=cy : principal point (렌즈 중심의 이미지 좌표)
  print("Camera Matrix K:")
  print(K)
  
  # 왜곡 계수 출력
  # k1, k2, k3: 방사 왜곡 — 렌즈 중심에서 멀수록 직선이 휘는 현상
  # p1, p2    : 접선 왜곡 — 렌즈와 이미지 센서가 완전히 평행하지 않을 때 발생
  print("\nDistortion Coefficients:")
  print(dist)
  
  # RMS 재투영 오차 출력 (3D 좌표를 다시 2D로 투영했을 때 실제 좌표와의 평균 픽셀 오차)
  print(f"\nRMS 재투영 오차: {ret:.4f} px")
  
  # -----------------------------
  # 3. 왜곡 보정 시각화
  # -----------------------------
  sample_path = images[0]                          # 시각화에 사용할 첫 번째 이미지 선택
  img_orig = cv2.imread(sample_path)               # 원본(왜곡 있는) 이미지 로드
  img_undist = cv2.undistort(img_orig, K, dist)    # 추정된 K와 dist로 왜곡 보정 적용
  
  h, w = img_orig.shape[:2]                        # 이미지 높이, 너비 추출
  
  # 원본과 보정 이미지를 가로로 나란히 붙일 빈 캔버스 생성 (가로 2배 크기)
  canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
  canvas[:, :w] = img_orig    # 왼쪽 절반에 원본 이미지 배치
  canvas[:, w:] = img_undist  # 오른쪽 절반에 왜곡 보정 이미지 배치
  
  # 두 이미지 사이에 흰색 구분선 그리기
  cv2.line(canvas, (w, 0), (w, h), (255, 255, 255), 2)
  
  # 각 이미지 위에 텍스트 레이블 표시
  cv2.putText(canvas, "Original", (10, 30),         # 원본 이미지 레이블
              cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
  cv2.putText(canvas, "Undistorted", (w + 10, 30),  # 왜곡 보정 이미지 레이블
              cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
  
  # -----------------------------
  # 4. 저장
  # -----------------------------
  # 결과 이미지를 outputs 폴더에 저장
  cv2.imwrite(str(output_dir / "hw01_calibration_result.jpg"), canvas)
  print("\n결과 저장 완료: outputs/hw01_calibration_result.jpg")
  
  # -----------------------------
  # 5. 출력
  # -----------------------------
  cv2.imshow("Camera Calibration Result", canvas)  # 결과 이미지 화면에 표시
  cv2.waitKey(0)           # 키 입력 대기 (0: 무한 대기)
  cv2.destroyAllWindows()  # 모든 OpenCV 창 닫기
  ```
- **주요코드**
  ```python
  cv2.findChessboardCorners(image, corner 개수) #체크보드 코너 검출
  cv2.calibrateCamera()                         #체크보드 corner와 실제 좌표를 이용해서 카메라 파라미터를 계산하는 함
  #  실제좌표는모든이미지에서동일한격자구조를가짐(한칸의실제크기: 25mm)
  #  체크보드는평면패턴이며코너검출에실패한이미지는캘리브레이션에서제외가능

  # 실제 3D 좌표 생성 (Z=0 평면, 단위: mm)
  objp *= square_size  # 한 칸 = 25mm

  # 체크보드 코너 검출 (2D 이미지 좌표)
  ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

  # 서브픽셀 정밀화 — 코너 위치를 더 정확하게 보정
  corners_refined = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)

  # 카메라 내부 행렬 K, 왜곡 계수 dist 계산
  ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, img_size, None, None
  )
  # K[0,0]=fx, K[1,1]=fy : 픽셀 단위 focal length
  # K[0,2]=cx, K[1,2]=cy : principal point (렌즈 중심)
  # dist = [k1, k2, p1, p2, k3]
  #   k1,k2,k3 : 방사 왜곡 (렌즈 중심에서 멀수록 직선이 휘어짐)
  #   p1,p2    : 접선 왜곡 (렌즈-센서 비평행으로 발생)

  # 왜곡 보정 적용
  img_undist = cv2.undistort(img_orig, K, dist)
  ```
- **결과물**:
<img width="971" height="442" alt="image" src="https://github.com/user-attachments/assets/d5d76ad4-819f-4836-8e6a-d3edca227d8c" />
<img width="2592" height="1058" alt="image" src="https://github.com/user-attachments/assets/a3316399-841d-4bef-828a-d7644efca596" />




## 0202. 이미지 Rotation & Transformation
- **설명**: 한 장의 이미지에 회전, 크기 조절, 평행이동을 적용
- **요구사항**:
  - 이미지의 중심 기준으로 +30도 회전
  - 회전과 동시에 크기를 0.8로 조절
  - 그 결과를 x축 방향으로 +80px, y축 방향으로 -40px만큼 평행이
- **코드**
  ```python
  import cv2          # OpenCV: 이미지 처리 및 기하 변환 함수 제공
  import numpy as np  # NumPy: 행렬 연산 및 배열 생성
  from pathlib import Path  # Path: 운영체제 독립적인 파일 경로 처리
  
  # 결과 이미지를 저장할 출력 폴더 생성 (이미 존재해도 오류 없이 통과)
  output_dir = Path("./outputs")
  output_dir.mkdir(parents=True, exist_ok=True)
  
  # 변환할 원본 이미지 로드 (BGR 컬러)
  img = cv2.imread("images/rose.jpg")
  
  # 이미지 로드 실패 시 예외 발생 (파일 경로 또는 파일명 확인 필요)
  if img is None:
      raise FileNotFoundError("이미지를 찾지 못했습니다.")
  
  h, w = img.shape[:2]    # 이미지 높이(h), 너비(w) 추출
  center = (w / 2, h / 2) # 회전 기준점: 이미지 정중앙 좌표
  
  # -----------------------------
  # 1. 회전 + 크기 조절 행렬 생성
  # 이미지 중심 기준 +30도 회전, 크기 0.8
  # -----------------------------
  # getRotationMatrix2D(회전 중심, 각도, 스케일)
  # 각도 양수 → 반시계 방향 회전
  # 반환값 M은 (2x3) Affine 변환 행렬
  M = cv2.getRotationMatrix2D(center, 30, 0.8)
  # M = [[cos*s, -sin*s, tx],
  #       [sin*s,  cos*s, ty]]
  # cos*s, sin*s : 회전+스케일 성분
  # tx, ty       : 회전 후 이미지 중심 보정을 위한 평행이동 성분
  
  # -----------------------------
  # 2. 평행이동 반영
  # x축 +80px, y축 -40px
  # 회전 행렬의 마지막 열에 tx, ty를 더함
  # -----------------------------
  M[0, 2] += 80   # 변환 행렬의 x 평행이동 성분에 +80px 추가 (오른쪽으로 이동)
  M[1, 2] += -40  # 변환 행렬의 y 평행이동 성분에 -40px 추가 (위쪽으로 이동)
  
  # -----------------------------
  # 3. Affine 변환 적용
  # -----------------------------
  # warpAffine: 2x3 행렬 M을 이용해 이미지에 Affine 변환(회전+스케일+평행이동) 적용
  # 출력 크기는 원본과 동일한 (w, h)로 설정
  img_transformed = cv2.warpAffine(img, M, (w, h))
  
  # -----------------------------
  # 4. 변환 행렬 출력
  # -----------------------------
  print("변환 행렬 M (2x3):")
  print(M)  # 최종 변환 행렬 값 확인 (회전 + 스케일 + 평행이동 합산 결과)
  
  # -----------------------------
  # 5. 시각화용 canvas 구성 (원본 | 변환)
  # 두 이미지를 화면에 맞게 리사이즈 후 hstack으로 나란히 배치
  # -----------------------------
  MAX_W = 640                      # 한 장당 최대 표시 너비 (픽셀) — 화면 초과 방지
  scale = min(1.0, MAX_W / w)      # 원본이 MAX_W보다 크면 축소 비율 계산, 작으면 1.0 유지
  disp_w = int(w * scale)          # 표시할 이미지 너비 (스케일 적용)
  disp_h = int(h * scale)          # 표시할 이미지 높이 (스케일 적용, 비율 유지)
  
  img_orig_small  = cv2.resize(img,             (disp_w, disp_h))  # 원본 이미지 리사이즈
  img_trans_small = cv2.resize(img_transformed, (disp_w, disp_h))  # 변환 이미지 리사이즈
  
  # 각 이미지 좌측 상단에 텍스트 레이블 표시
  cv2.putText(img_orig_small,  "Original",                     (10, 30),  # 원본 레이블
              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
  cv2.putText(img_trans_small, "Rotated + Scaled + Translated", (10, 30),  # 변환 레이블
              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
  
  # 두 이미지 사이 구분을 위한 흰색 세로선 생성 (높이 x 2px x 3채널, 값 255=흰색)
  divider = np.full((disp_h, 2, 3), 255, dtype=np.uint8)
  
  # 원본 | 구분선 | 변환 순서로 가로 방향 연결 → 하나의 비교 이미지 완성
  canvas = np.hstack([img_orig_small, divider, img_trans_small])
  
  # -----------------------------
  # 6. 저장
  # -----------------------------
  # 완성된 비교 이미지를 outputs 폴더에 저장
  cv2.imwrite(str(output_dir / "hw02_transform_result.jpg"), canvas)
  print("\n결과 저장 완료: outputs/hw02_transform_result.jpg")
  
  # -----------------------------
  # 7. 출력
  # -----------------------------
  cv2.imshow("Rotation & Transformation Result", canvas)  # 결과 이미지 화면에 표시
  cv2.waitKey(0)           # 키 입력 대기 (0: 무한 대기)
  cv2.destroyAllWindows()  # 모든 OpenCV 창 닫기
  ```
- **주요코드**
  ```python
  cv2.getRotationMatrix2D() #회전행렬 생성
  cv2.warpAffine()          #회전, 크기 조절, 평행이동 적용
                            #평행이동은 회전 행렬의 마지만 열 값을 조정하는 방식으로 반영
  # 이미지 중심 기준 회전 행렬 생성
  # angle=+30 (반시계), scale=0.8 (크기 축소)
  M = cv2.getRotationMatrix2D(center, 30, 0.8)
  # M = [[cos*s, -sin*s, tx],
  #      [sin*s,  cos*s, ty]]

  # 평행이동: 회전 행렬의 마지막 열(translation)에 직접 더함
  M[0, 2] += 80   # x축 +80px
  M[1, 2] += -40  # y축 -40px
  
  # 회전 + 스케일 + 평행이동을 한 번에 적용
  img_transformed = cv2.warpAffine(img, M, (w, h))
  ```
- **결과물**:
<img width="2586" height="919" alt="image" src="https://github.com/user-attachments/assets/29a083c2-d9da-45bc-964a-c05c9be551cd" />
<img width="791" height="180" alt="image" src="https://github.com/user-attachments/assets/cdff625c-164b-4348-8509-0c5b32e0b757" />


## 0203. Stereo Disparity 기반 Depth 추
- **설명**:
  - 같은 장면을 왼쪽 카메라와 오른쪽 카메라에서 촬영한 두 장의 이미지를 이용해 깊이 추정
  - 두 이미지에서 같은 물체가 얼마나 옆으로 이동해 보이는지 계산하여 물체가 카메라에서 얼마나 떨어져 있는지 구할 수 있음
- **요구사항**:
  - 입력 이미지를 그레이스케일로 변환한 뒤 cv.StereoBM_create()를 사용하여 disparity map 계산
  - Disparity > 0인 픽셀만 사용하여 depth map 계산
  - ROI Painting, Frog, Teddy 각각에 대해 평균 disparity와 평균 depth를 계산
  - 세 ROI 중 어떤 영역이 가장 가까운지, 어떤 영역이 가장 먼지 해석
- **코드**
  ```python
  import cv2          
  import numpy as np  
  from pathlib import Path 
  
  # 결과 이미지를 저장할 출력 폴더 생성 (이미 존재해도 오류 없이 통과)
  output_dir = Path("./outputs")
  output_dir.mkdir(parents=True, exist_ok=True)
  
  # 좌/우 스테레오 이미지 로드 (동일한 장면을 두 카메라로 촬영한 이미지)
  left_color  = cv2.imread("images/left.png")   # 왼쪽 카메라 이미지 (BGR 컬러)
  right_color = cv2.imread("images/right.png")  # 오른쪽 카메라 이미지 (BGR 컬러)
  
  # 이미지 로드 실패 시 예외 발생 (파일 경로 또는 파일명 확인 필요)
  if left_color is None or right_color is None:
      raise FileNotFoundError("좌/우 이미지를 찾지 못했습니다.")
  
  # 카메라 파라미터 설정
  f = 700.0   # focal length (픽셀 단위) — 카메라가 이미지를 얼마나 확대해서 찍는지
  B = 0.12    # baseline (m 단위) — 좌/우 카메라 간 수평 거리
  
  # ROI(관심 영역) 설정: 각 물체의 위치를 (x, y, w, h) 형태로 정의
  # x, y: 좌측 상단 좌표 / w, h: 영역 너비, 높이
  rois = {
      "Painting": (55,  50,  130, 110),  # 배경 그림 영역
      "Frog":     (90,  265, 230, 95),   # 개구리 인형 영역
      "Teddy":    (310, 35,  115, 90)    # 테디베어 인형 영역
  }
  
  # 그레이스케일 변환 (StereoBM은 흑백 이미지 입력 필요)
  gray_left  = cv2.cvtColor(left_color,  cv2.COLOR_BGR2GRAY)  # 왼쪽 이미지 그레이스케일
  gray_right = cv2.cvtColor(right_color, cv2.COLOR_BGR2GRAY)  # 오른쪽 이미지 그레이스케일
  
  # -----------------------------
  # 1. Disparity 계산
  # -----------------------------
  # StereoBM: Block Matching 알고리즘으로 좌우 이미지의 픽셀 수평 이동량(disparity) 계산
  # numDisparities: 탐색할 최대 disparity 범위 (16의 배수, 클수록 멀리 있는 물체도 탐지)
  # blockSize: 매칭에 사용할 블록 크기 (홀수, 작을수록 세밀하지만 노이즈 증가)
  stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
  
  # 좌우 이미지로 disparity map 계산 (반환값은 int16, 실제 값의 16배로 스케일됨)
  disparity_raw = stereo.compute(gray_left, gray_right)
  
  # 실수형으로 변환 후 16으로 나눠 실제 disparity 값 복원
  # disparity 값이 클수록 해당 물체는 카메라에 더 가까운 것
  disparity = disparity_raw.astype(np.float32) / 16.0
  
  # -----------------------------
  # 2. Depth 계산
  # Z = fB / d
  # -----------------------------
  # disparity가 0 이하인 픽셀은 유효하지 않으므로 제외 (매칭 실패 영역)
  valid_mask = disparity > 0
  
  # depth map 초기화 (유효하지 않은 픽셀은 0으로 유지)
  depth_map = np.zeros_like(disparity)
  
  # 유효 픽셀에 대해 depth 계산: Z = f * B / d
  # f: focal length, B: baseline, d: disparity
  # disparity가 클수록(가까울수록) depth는 작아짐
  depth_map[valid_mask] = (f * B) / disparity[valid_mask]
  
  # -----------------------------
  # 3. ROI별 평균 disparity / depth 계산
  # -----------------------------
  results = {}  # 각 ROI의 결과를 저장할 딕셔너리
  
  for name, (x, y, w, h) in rois.items():  # ROI를 하나씩 순회
      d_patch = disparity[y:y + h, x:x + w]  # ROI 영역의 disparity 값 추출
      z_patch = depth_map[y:y + h, x:x + w]  # ROI 영역의 depth 값 추출
  
      roi_valid = d_patch > 0  # ROI 내 유효한 픽셀(disparity > 0)만 선택
  
      # 유효 픽셀이 있으면 평균 계산, 없으면 기본값(0, inf) 사용
      avg_disp  = float(d_patch[roi_valid].mean()) if roi_valid.any() else 0.0
      avg_depth = float(z_patch[roi_valid].mean()) if roi_valid.any() else float("inf")
  
      results[name] = {"disp": avg_disp, "depth": avg_depth}  # 결과 저장
  
  # -----------------------------
  # 4. 결과 출력
  # -----------------------------
  # 헤더 출력 (열 정렬을 위해 포맷 문자열 사용)
  print(f"{'ROI':<12} {'평균 Disparity':>16} {'평균 Depth (m)':>16}")
  print("-" * 46)
  
  # 각 ROI의 평균 disparity와 평균 depth 출력
  for name, val in results.items():
      print(f"  {name:<10} {val['disp']:>16.2f} {val['depth']:>16.4f}")
  
  # depth 기준으로 가장 가깝고 먼 ROI 판별 (depth가 작을수록 가까움)
  closest  = min(results, key=lambda k: results[k]["depth"])  # depth 최솟값 → 가장 가까운 ROI
  farthest = max(results, key=lambda k: results[k]["depth"])  # depth 최댓값 → 가장 먼 ROI
  print(f"\n가장 가까운 ROI: {closest}  (depth {results[closest]['depth']:.4f} m)")
  print(f"가장 먼 ROI    : {farthest}  (depth {results[farthest]['depth']:.4f} m)")
  
  # -----------------------------
  # 5. disparity 시각화
  # 가까울수록 빨강 / 멀수록 파랑
  # -----------------------------
  disp_tmp = disparity.copy()       # 원본 disparity를 보존하기 위해 복사본 사용
  disp_tmp[disp_tmp <= 0] = np.nan  # 유효하지 않은 픽셀(0 이하)을 NaN으로 마킹
  
  # 유효한 disparity 값이 하나도 없으면 시각화 불가
  if np.all(np.isnan(disp_tmp)):
      raise ValueError("유효한 disparity 값이 없습니다.")
  
  # 상하위 5% 극단값 제거 후 정규화 범위 계산 (노이즈 영향 최소화)
  d_min = np.nanpercentile(disp_tmp, 5)   # 하위 5% 값을 최솟값으로 사용
  d_max = np.nanpercentile(disp_tmp, 95)  # 상위 5% 값을 최댓값으로 사용
  
  # 최솟값과 최댓값이 같을 경우 0 나눗셈 방지를 위해 미세한 값 추가
  if d_max <= d_min:
      d_max = d_min + 1e-6
  
  # disparity 값을 0~1 범위로 정규화
  disp_scaled = (disp_tmp - d_min) / (d_max - d_min)
  disp_scaled = np.clip(disp_scaled, 0, 1)  # 0~1 범위를 벗어나는 값 클리핑
  
  # 정규화된 값을 0~255 uint8로 변환 (colormap 적용을 위해 필요)
  disp_vis = np.zeros_like(disparity, dtype=np.uint8)
  valid_disp = ~np.isnan(disp_tmp)                                        # NaN이 아닌 유효 픽셀 마스크
  disp_vis[valid_disp] = (disp_scaled[valid_disp] * 255).astype(np.uint8) # 유효 픽셀만 값 할당
  
  # JET colormap 적용: 높은 값(가까운 물체) → 빨강, 낮은 값(먼 물체) → 파랑
  disparity_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
  
  # -----------------------------
  # 6. depth 시각화
  # 가까울수록 빨강 / 멀수록 파랑
  # -----------------------------
  depth_vis = np.zeros_like(depth_map, dtype=np.uint8)  # depth 시각화 배열 초기화
  
  if np.any(valid_mask):  # 유효한 depth 픽셀이 하나라도 있으면 시각화 진행
      depth_valid = depth_map[valid_mask]  # 유효 픽셀의 depth 값만 추출
  
      # 상하위 5% 극단값 제거 후 정규화 범위 계산
      z_min = np.percentile(depth_valid, 5)   # 하위 5% 값 → 최솟값
      z_max = np.percentile(depth_valid, 95)  # 상위 5% 값 → 최댓값
  
      # 최솟값과 최댓값이 같을 경우 0 나눗셈 방지
      if z_max <= z_min:
          z_max = z_min + 1e-6
  
      # depth 값을 0~1 범위로 정규화
      depth_scaled = (depth_map - z_min) / (z_max - z_min)
      depth_scaled = np.clip(depth_scaled, 0, 1)  # 0~1 범위를 벗어나는 값 클리핑
  
      # depth는 클수록 멀기 때문에 반전
      # 반전 후: 가까운 물체(작은 depth) → 1(빨강), 먼 물체(큰 depth) → 0(파랑)
      depth_scaled = 1.0 - depth_scaled
  
      # 유효 픽셀에만 0~255 값 할당
      depth_vis[valid_mask] = (depth_scaled[valid_mask] * 255).astype(np.uint8)
  
  # JET colormap 적용: 가까운 물체 → 빨강, 먼 물체 → 파랑
  depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
  
  # -----------------------------
  # 7. Left / Right 이미지에 ROI 표시
  # -----------------------------
  left_vis  = left_color.copy()   # 원본 보존을 위해 왼쪽 이미지 복사
  right_vis = right_color.copy()  # 원본 보존을 위해 오른쪽 이미지 복사
  
  for name, (x, y, w, h) in rois.items():  # 각 ROI를 이미지에 시각화
      # 왼쪽 이미지에 ROI 사각형 및 이름 표시
      cv2.rectangle(left_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)  # 초록 사각형
      cv2.putText(left_vis, name, (x, y - 8),                           # 사각형 위에 이름 표시
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
  
      # 오른쪽 이미지에도 동일한 ROI 사각형 및 이름 표시
      cv2.rectangle(right_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
      cv2.putText(right_vis, name, (x, y - 8),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
  
  # -----------------------------
  # 8. 저장
  # -----------------------------
  cv2.imwrite(str(output_dir / "hw03_left_roi.jpg"),      left_vis)        # ROI 표시된 왼쪽 이미지
  cv2.imwrite(str(output_dir / "hw03_right_roi.jpg"),     right_vis)       # ROI 표시된 오른쪽 이미지
  cv2.imwrite(str(output_dir / "hw03_disparity_map.jpg"), disparity_color) # disparity map
  cv2.imwrite(str(output_dir / "hw03_depth_map.jpg"),     depth_color)     # depth map
  print("\n결과 저장 완료: outputs/hw03_*.jpg")
  
  # -----------------------------
  # 9. 출력
  # -----------------------------
  # 상단: 좌 이미지(ROI) | 우 이미지(ROI) 나란히 배치
  top    = np.hstack([left_vis, right_vis])
  
  # 하단: disparity map | depth map 나란히 배치
  bottom = np.hstack([disparity_color, depth_color])
  
  # 상단과 하단의 너비가 다를 경우 하단을 상단 크기에 맞게 리사이즈
  if bottom.shape[1] != top.shape[1]:
      bottom = cv2.resize(bottom, (top.shape[1], top.shape[0]))
  
  # 상단과 하단을 세로로 합쳐 최종 결과 이미지 구성
  result = np.vstack([top, bottom])
  
  cv2.imshow("Stereo Depth Estimation", result)  # 최종 결과 화면에 표시
  cv2.waitKey(0)           # 키 입력 대기 (0: 무한 대기)
  cv2.destroyAllWindows()  # 모든 OpenCV 창 닫기
  ```
- **주요코드**
  ```python
  # StereoBM으로 disparity map 계산
  # 결과는 int16, 실제 값의 16배로 반환됨
  stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
  disparity_raw = stereo.compute(gray_left, gray_right)
  disparity = disparity_raw.astype(np.float32) / 16.0  # 실제 disparity 복원

  # Depth 계산: Z = fB / d
  # disparity > 0인 픽셀만 유효 (0 이하는 계산 불가)
  valid_mask = disparity > 0
  depth_map[valid_mask] = (f * B) / disparity[valid_mask]
  # f  : focal length (픽셀)
  # B  : baseline, 두 카메라 간 거리 (m)
  # d  : disparity 값 — 클수록 가까운 물체

  # ROI별 평균 계산 (유효 픽셀만 사용)
  roi_valid = d_patch > 0
  avg_disp  = d_patch[roi_valid].mean()
  avg_depth = z_patch[roi_valid].mean()
  ```
- **결과물**:
<img width="1806" height="1549" alt="image" src="https://github.com/user-attachments/assets/cae0e80c-0f5e-43b8-9c44-e1598c15c86c" />
<img width="836" height="354" alt="image" src="https://github.com/user-attachments/assets/87a4a7a7-5300-46dc-bf25-8aecdf0ef03f" />




