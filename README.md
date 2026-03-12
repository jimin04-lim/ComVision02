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
  #       [sin*s,  cos*s, ty]]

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




