# live2d-parts-studio (PoC)

완성된 단일 일러스트를 Live2D용 파츠로 나누는 작업을 AI 분할 모델이 얼마나 줄여 줄 수 있는지 확인하는 **기술 검증 프로젝트**입니다.
Photoshop과 Live2D Cubism을 대체하지 않습니다. AI 이미지 생성이나 복원은 하지 않으며, 결과물은 항상 **원본 픽셀을 그대로** 사용합니다.

```
원본 PNG → AI 마스크(SAM 2.1 / MobileSAM / See-through 파서) → 원본 픽셀로 파츠 추출 → PSD → Photoshop 보정 → Cubism
```

## 구성

| 경로 | 내용 |
|---|---|
| `backend/app/segmentation/` | 공통 분할 인터페이스(`Prompt`: +점, −점, 박스, 이전 마스크로 수정)와 모델 백엔드 |
| `backend/app/image_processing/` | 원본 읽기(읽기 전용, 해시), 마스크 연산, 픽셀 보존 파츠 추출 |
| `backend/app/exporters/psd.py` | ag-psd(Node)로 PSD 작성 → psd-tools로 다시 읽어 독립 검증 |
| `backend/app/server.py` | 뷰어용 로컬 서버 (**127.0.0.1에만 바인딩**) |
| `tools/poc-viewer/` | 결과 확인용 HTML 뷰어 |
| `tools/psd-export/` | Node PSD 작성기 (`ag-psd`, `pngjs`) |
| `scripts/` | `l2d.ps1` 실행기, 벤치마크, 파서 실행, 내보내기, 좌표 그리드 |
| `workspace/<캐릭터>/` | `original/`(원본, 덮어쓰지 않음) `masks/` `parts/` `previews/` `benchmarks/` `exports/` |
| `docs/` | 단계별 검증 문서 |

## 설치

[docs/00-environment.md](docs/00-environment.md) §2, §5 참고. 요약:

```powershell
copy local.example.json local.json     # python / models_dir / see_through_dir 경로 수정
python -m venv backend\.venv
backend\.venv\Scripts\pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130   # CPU 전용이면 .../whl/cpu
$env:SAM2_BUILD_CUDA="0"; backend\.venv\Scripts\pip install --no-build-isolation -r backend\requirements\base.txt
cd tools\psd-export; npm install; cd ..\..
```

모델 파일(`models_dir`에 둠):
- `sam2.1_hiera_tiny.pt`, `sam2.1_hiera_small.pt`: https://dl.fbaipublicfiles.com/segment_anything_2/092824/
- `mobile_sam.pt`: https://github.com/ChaoningZhang/MobileSAM/tree/master/weights
- `see-through-l2d_sam_iter2/checkpoint-18000.pt`: HF `24yearsold/l2d_sam_iter2` (+ `git clone https://github.com/shitagaki-lab/see-through` 후 그 경로를 `see_through_dir`에 지정)

## 사용

```powershell
.\scripts\l2d.ps1 env                                  # 환경 검증
.\scripts\l2d.ps1 test                                 # 픽셀 보존 / PSD / 좌표 테스트
.\scripts\l2d.ps1 bench  hukseol                       # 3모델 × cuda,cpu 벤치마크 (workspace/hukseol/prompts.json 필요)
.\scripts\l2d.ps1 parse  hukseol cuda                  # See-through 자동 19클래스 분할
.\scripts\l2d.ps1 export hukseol sam2.1_small__cuda    # 조합식(recipe)으로 파츠 PNG/JSON + PSD 2종 + 재검증
.\scripts\l2d.ps1 sheets hukseol                       # 비교 이미지, 파츠 개요, 성능 요약
.\scripts\l2d.ps1 viewer                               # http://127.0.0.1:8765/
```

벤치마크 배경색 바꾸기: `python scripts/benchmark.py --character baekseol --devices cuda --bg 128`

검증 결과: [docs/04-poc-report.md](docs/04-poc-report.md) (Phase 0~3), [docs/09-extended-poc-report.md](docs/09-extended-poc-report.md) (Phase 4~5), [docs/10-see-through-layer-decomposition.md](docs/10-see-through-layer-decomposition.md) (See-through)
**최종 정리(확보 기술, 파츠별 권장 복원, PSD 경로, Photoshop 확인 항목): [docs/11-technology-summary.md](docs/11-technology-summary.md)**

### Phase 4~5 (업스케일, 복원)

venv의 python으로 실행합니다(`local.json`의 `python`). 순서:

```powershell
python scripts/upscale_bench.py --character hukseol --methods lanczos,realcugan-x3-conservative --scales 3   # 업스케일 후보 실행 (subprocess 격리)
python scripts/upscale_compare.py --character hukseol --candidates "lanczos:3,realcugan-x3-conservative:3"   # 같은 배율 비교 이미지
python scripts/make_working.py --character hukseol --method realcugan-x3-conservative --scale 3 --suffix _sel `
       --recipes '{"*":"U()","eye_r":"P(''eyes'') & B","eye_l":"P(''eyes'') & B","face":"P(''face'',''nose'',''ears'')"}'
python scripts/run_parser.py --character hukseol_up3x_sel --device cuda                                      # (U()는 원본 마스크 확대, 파서는 눈·얼굴용)
python scripts/export_parts.py --character hukseol_up3x_sel                                                  # 작업본 파츠 + 복원 전 PSD
python scripts/restore_face.py --character hukseol_up3x_sel --methods pushpull,lama_big,lama_anime          # 얼굴 복원 (sd15 선택)
python scripts/restore_part.py --character hukseol_up3x_sel --methods pushpull,lama_anime                   # 뒷머리, 상의, 치마, 다리, 팔
python scripts/build_restored.py --character hukseol_up3x_sel --select "a=face/pushpull,b=hair_back/lama_anime,c=body_under_ribbon/lama_anime"
python scripts/move_test.py --character hukseol_up3x_sel                                                     # 이동 전후 빈 공간
python scripts/eye_split.py --character hukseol_up3x_sel                                                     # 눈 세부 분리
```

- 추가 모델: `models_dir/upscale/` (Real-ESRGAN, Real-CUGAN), `models_dir/inpaint/` (LaMa .pt), SD1.5 inpainting은 HF 캐시(`HF_HOME`, 기본 `<models_dir>/../hf_cache`)
- 생성 픽셀은 항상 `generated*.mask.png`로 따로 기록되고, 원본 파츠 픽셀은 바뀌지 않습니다(`tests/test_restore.py`).
- 작업본 폴더(`*_up3x_sel`)는 AI 확대 이미지이며 작가 원본이 아닙니다(`SOURCE.json`).

### 작업 데이터를 다른 드라이브에 두기

```powershell
python scripts/relocate_workspace.py --target D:/live2d-parts-studio-env/workspace           # 점검만
python scripts/relocate_workspace.py --target D:/live2d-parts-studio-env/workspace --apply   # 복사·해시 대조 후 workspace를 정션으로 교체
```
`workspace/` 경로는 그대로 유지되므로 스크립트와 뷰어를 바꿀 필요가 없습니다. 탐색기 등에서 `workspace` 안의 폴더를 열어 두면 이름 변경이 거부됩니다.
### See-through 레이어 분해 (RTX 3050 8GB: NF4 1024까지)

```powershell
python scripts/run_seethrough.py --character hukseol --mode nf4 --resolution 1024 --extra "--no_group_offload --resolution_depth 512"   # 공식 스크립트 + RAM/디스크 감시
python scripts/seethrough_analyze.py --character hukseol --run nf4_1024                                                                # 원본 대비 변형, 레이어 시트
python scripts/seethrough_hybrid.py  --character hukseol --run nf4_1024 --base hukseol_up3x_sel --new hukseol_up3x_st                  # 가려진 곳만 See-through로 채운 작업본
python scripts/seethrough_restore_sheet.py --base hukseol_up3x_sel --new hukseol_up3x_st; python scripts/seethrough_move_sheet.py --base hukseol_up3x_sel --new hukseol_up3x_st
```
`build_restored.py` 선택 예시와 결과는 [docs/10-see-through-layer-decomposition.md](docs/10-see-through-layer-decomposition.md)에 있습니다. 확인용 이미지는 `workspace/<캐릭터>/seethrough/review/`에 있습니다.

### prompts.json (캐릭터별)
- `parts[]`: `box`, `positive`, `negative`, `refine`, `crop`(작은 파츠), `parser_class`
- `recipe`: 최종 마스크 조합식. `S`(SAM), `S2('run','alt1')`, `P('hair',...)`(파서), `M('part')`(다른 파츠), `B`(박스), `CR`/`CL`(캐릭터 오른쪽/왼쪽 반)
- `psd_layout`: 위 → 아래 레이어 순서와 그룹. 위 레이어가 픽셀을 우선 가져감(배타 할당)

## 원칙

- 원본 파일은 읽기만 합니다(SHA-256으로 변경 여부 확인). 파츠는 원본과 같은 캔버스 크기와 좌표를 쓰고, 선택된 영역의 RGB와 알파를 바이트 단위로 그대로 유지합니다.
- 가려진 영역은 복원하지 않습니다. 모든 파츠는 `needs_manual_restoration`와 `validation_status`(`unreviewed`/`ok`/`partial`/`failed`) 값을 가지며, 자동으로 `ok`가 되지 않습니다.
- L/R은 **캐릭터 본인 기준**입니다(화면 왼쪽 = 캐릭터의 오른쪽).
- 원본, 생성물, PSD, 모델, venv는 git에 포함하지 않습니다.
