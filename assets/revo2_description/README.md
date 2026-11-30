# Revo2 오른손 모델 (revo2_shape.py용)

| 파일 | 내용 |
|---|---|
| `revo2_right_hand.urdf` | BrainCo 공식 오른손 URDF, 변경 없이 복사 |
| `right_hand_points.json` | 공식 충돌 메시(`meshes/revo2_right_hand/*_link.STL`)에서 면적 비례로 뽑은 겉면 점 5550개 (mm, 링크 좌표계). `make_points.py`로 다시 만들 수 있음 |
| `make_points.py` | 위 점 파일을 만드는 스크립트 |
| `LICENSE` | 원본 저장소의 Apache License 2.0 |

출처: https://github.com/BrainCoTech/revo2_description, 커밋 `92cc697c7fa691db59404ce52344f3969a5ef7a6` (Apache-2.0). 메시 파일 자체(약 7MB)는 저장소에 넣지 않았고, `revo2_shape.py`가 만든 3D 보기 페이지가 같은 커밋의 메시를 GitHub에서 직접 불러옵니다.

공식 README의 관절 범위(엄지 굽힘 0~59도, 엄지 회전 0~90도, 네 손가락 0~81도)는 2026-11-30에 이 손 펌웨어가 돌려준 최대 위치(60, 89, 81)와 같았습니다.
