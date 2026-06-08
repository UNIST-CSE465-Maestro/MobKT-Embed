# MobKT-Embed

> author: Jeongwoo Chae

## Design
> Objective: 학습 자료 본문에 sentence 단위 concept profiling 수행.
> Concept Profiler 파이프라인 설계, 임베딩 모델 선택.

D1. 멀티컨셉을 어떻게 다룰 것인가?
- single concept은 간단함.
- multi-concept은 top-K 절단과 정밀한 threshold 설정이 필요, 단일 컨셉보다 더 현실적

D1-1. multi-concept은 독립 가정, hierarchical concept은 어떻게 다룰지?
- softmax($\tau=0.03$) profile. 프로파일러 평가는 top-1 만 다룸.
- 계층적 concept 추출은 모델 자체를 여러 레벨로 나누어서 적용해야 할 것 같음.
   - e.g. Tree 표현: 수학(대수학(선형대수, 정수론), 해석학(미적분학, 미분방정식, 복소해석학)) 이라고 쳤을 때,
      1. 수학인가? -> yes
      2. softmax [대수학, 해석학] = [0.67, 0.33]
      3. top-1 인 대수학의 logit 이 0.67 > 0.6 (threshold; 하이퍼파라미터)
      4. 대수학인가? -> yes
      5. softmax [선형대수, 정수론] = [0.55, 0.45]
      6. top-1 인 선형대수의 logit 이 0.55 <= 0.6
      7. 대수학으로 최종 분류.
   - 복잡하기 때문에 독립 가정으로 진행했음.
   - Statics2011 은 Hierarchical KC로 라벨링되어 있는데, Access Request 승인이 안 나서 MMLU 로 대체함.
   - MMLU 는 subject 가 완전히 독립적이지 않아서(i.e. high_school_mathematics vs. college_mathematics) top-1 평가에 노이즈가 있음.

D1-2. 컨셉 프로파일러 데이터셋은 어떻게 구성하는가?
- 이미 존재하는 데이터셋 몇 가지
   - **Statics2011** (공학역학, F2011 KC 81개, hierarchical)
   - **Algebra2005** (math, 112 KC, fine-grained, DataShop) - Statics2011 포맷과 같음
   - **NIPS34 / Eedi** (math, multi-level subject tree, hierarchical)
   - **ASSISTments2009** (math, flat KC, single-concept)
   - [ref.](https://pykt-toolkit.readthedocs.io/en/latest/datasets.html)
- synthetic 으로 만든다면: 어떤 형태가 이상적인가?
   - LLM에 KC 라벨 + few-shot 먹여서 생성
   - 데이터셋 품질이 중요하니까 직접 샘플링해야 할 수도 있음
   - 분리가 잘 안 되는 유형에 대해 큐레이션하거나 adversarial하게 추가 학습 데이터를 만들어서 임베딩 모델을 직접 파인튜닝하는 과정에 쓸 수 있을 것

D2. 어떤 모델을 사용할 것인지?
| Model Family | Provider | Ref. | Repo | Backbone | Description | Sizes | Embed Dim |
|---|---|---|---|---|---|---|---|
| F2LLM-v2 | codefuse-ai | [arXiv:2603.19223](https://arxiv.org/abs/2603.19223) | [HF](https://huggingface.co/codefuse-ai/F2LLM-v2-0.6B) | Qwen3 (bidirectional) | 2-stage training + MRL + pruning + distillation / Last-token pooling | 160M / 330M / 0.6B / 1.7B / 4B | 1024 / 1024 / 1024 / 2048 / 2560 |
| Qwen3-Embedding | Alibaba | [arXiv:2506.05176](https://arxiv.org/abs/2506.05176) | [HF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Qwen3 (causal LM) | Qwen3 base + contrastive ft. MRL (32–1024). 32K ctx | 0.6B / 4B | up to 1024 / 2560 |
| harrier-oss-v1 | Microsoft | [Bing blog (2026-04)](https://blogs.bing.com/search/April-2026/Microsoft-Open-Sources-Industry-Leading-Embedding-Model) | [HF](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) | Gemma3 (270M) / Qwen3 (0.6B) | contrastive ft + distillation / Decoder-only / Last-token pooling + L2 norm | 270M / 0.6B | 640 / 1024 |

- 전부 decoder-LM-as-encoder 계열이라서 last-token 임베딩이 anisotropy 경향을 보일 수도 있음
- 전부 다국어 지원
- 전부 instruction-aware

D2-1. 벤치마크 방법?
1. (표준) MTEB 데이터셋 기반 측정
   - ArxivClusteringS2S
   - BiorxivClusteringS2S
   - MedrxivClusteringS2S
   - STSBenchmark
   - aSTS-EI
2. 실제 Concept Profiler 에 적용했을 때의 성능 측정

D3. 파이프라인 디자인 (처음 아이디어)
1. 본문에 경량 임베딩 모델을 sliding window 로 빠르게 스캔하면서 임베딩 벡터 $v$ 추출
2. Concept Centroid $c$ 에 대해 $v \cdot c_i = s$ 로 어텐션 계산
3. $s$ 가 drift 하는 지점이 concept 경계
4. Quiz 를 생성할 때만 더 성능 좋은 모델 사용. MRL 사용하면 일관성 있는 결과를 얻을 수 있을 것

D3-1. 문제점: 정직하게 스캔하면 경량 모델이더라도 매우 느림.
- 분할정복으로 개선할 수 있을 듯
- 그런데 유사도 기반 탐색은 개념 A와 A 사이에 B가 있을 수 있으니(추이성 보장 없음) 실패
- 임베딩 벡터 자체를 쓴다? 잘 모르겠음
- 어차피 토큰 단위가 아니라 문장 단위로 분류하는 게 의미상 더 적합할 것.
   1. sentence 단위로 절단
      - Option1: 문장부호(.,?!) 기반 정규식 사용
      - Option2: structured output 적용한 SLM 사용 (e.g. "문장1" 과 "문장2" 는 다음 Concept Mapping 에서 동일한 분류인가?)
   2. sentence 마다 임베딩 벡터 $v$ 추출
   3. Concept Centroid $c$ 에 대해 $v \cdot c_i = s_i$ 로 코사인 유사도 계산
   4. 유사도 벡터 $s$ 에 대해 softmax 계산: $p_i = \frac{e^{s_i / \tau}}{\sum_j e^{s_j / \tau}}$
   5. $\hat{p} = \text{max } p_i$ 일 때 $\hat{p} > t$ 이면 채택, 아니면 Concept 분류 실패 (독립 multi-concept 가정. 추후 데이터셋에 따라 필요시 hierarchical concept 로 수정)
   6. 성능 측정 후 하이퍼파라미터 scaling factor $\tau$, threshold $t$ 재조정

D3-2. Concept Centroid 는 뭘 써야 하나?
- 처음 아이디어는 개념 자체를 임베딩으로 내리기: Embed("Linear Algebra")
- 보다 정확한 건 sentence-concept 이 라벨링된 데이터셋으로부터 embedding vector 의 centroid 를 뽑는 것
- 여기에 개념 자체를 임베딩으로 내린 값과 가중합할 수 있음
- 의미론적으로 뭐가 맞는지 잘 모르겠음. 여러 옵션을 시도해보고 practical in use 의 최적 결정을 내려야 함
- 현재는 MMLU 데이터셋의 질문을 각각 임베딩 스페이스로 내리고 산술평균으로 centroid 를 계산함
   - 기하평균이 더 적절할 수 있음
   - isotropy 가정이 깔려 있음. anisotropic 모델은 벤치마크 점수 저하가 조용히 발생할 수 있음

D3-3. Concept 의 독립 가정이 심하게 깨지는 경우?
- MMLU 데이터셋은 high_school_mathematics / college_mathematics / abstract_algebra 처럼 임베딩 상으로 거리가 멀지 않은 라벨들이 많음
- Statics2011 도 비슷한 문제가 발생할 것으로 생각됨
- Negative Pair 를 추출해서 추가 학습 돌리면 될 듯 (Supervised SimCSE 방법론)

> Updated: 260607
D4. 클래스별 Centroid보다 per-prompt 매칭(KNN)이 확실한 우위에 있음

## Pipeline
> Updated: 260607
```mermaid
flowchart TD
 	 subgraph PP["Preprocessing"]
	     PDF["Raw PDF"] -. Extract .-> CNT
	     subgraph CNT["Content"]
			   CNT1["Text"]
			   CNT2["VLM Description of Image"]
				CNT3["Text/Image bbox"]
		  end
	     CNT1 --> MD
     	  CNT2 --> MD
	     MD["Markdown"] --> SS["Sentence Segmentation"]
	     subgraph CP["Concept Profiler"]
		      SS -. Embedding Model .-> CS
	      	DS[("Sentence-Concept Corpus")] -. Embedding Model .-> CS
		      CS["Cosine Similarity"] -. Top-K .-> RC["Related Concepts"]
	     end
	     RC -. Confidence Filtering .-> CTS["Concept-Tagged Sentences"]
    end
```

---

## Repo

### bench/
> MTEB 기반 벤치마크

| Dataset | Ref. | Description | Size | #(Label) | Task / Concept Type |
|---|---|---|---|---|---|
| arxiv-clustering-s2s | [HF](https://huggingface.co/datasets/mteb/arxiv-clustering-s2s) | arXiv 논문 제목 클러스터링 | 732723 sentences | 180 | Clustering / Hierarchical |
| biorxiv-clustering-s2s | [HF](https://huggingface.co/datasets/mteb/biorxiv-clustering-s2s) | bioRxiv 논문 제목 클러스터링 (v2) | 53787 sentences | 26 | Clustering / Single |
| medrxiv-clustering-s2s | [HF](https://huggingface.co/datasets/mteb/medrxiv-clustering-s2s) | medRxiv 논문 제목 클러스터링 (v2) | 17647 sentences | 51 | Clustering / Single |
| stsbenchmark-sts | [HF](https://huggingface.co/datasets/mteb/stsbenchmark-sts) / [stsb-multi-mt](https://github.com/PhilipMay/stsb-multi-mt) | STS Benchmark, 문장 쌍에 0–5 유사도 점수 라벨링 | 8628 sentence pairs (train 5749 + val 1500 + test 1379) | - | STS regression |
| asts-ei | [GitHub](https://github.com/doheejin/aSTS-EI) / [AIED'24](https://doi.org/10.1007/978-3-031-64299-9_30) | TOEFL-QA 기반 aspect-wise STS; Question + Options + Story 서브태스크 포함 | 6760 sentence pairs (Q 2654 + O 2654 + S 1452) | - | aspect-based STS regression |

```bash
cd bench/
./setup.sh
./sweep.sh
```

### profiler/
> Concept Profiler 기반 벤치마크
> Statics2011 F2011 KC 기준 build


#### Old version
**(1) independent (2) multi-concept 가정**

Preprocessing
- 57개의 subject 에 대한 concept centroid 추출
- MMLU validation split, subject 당 20개 사용

Benchmark
- MMLU test split, subject 당 10개 사용

```bash
cd profiler/
./setup.sh
./sweep.sh
```

#### Latest version
`profiler.py build`
- Generate index from (KC, prompt) pairs
- Method
   - `centroid` : per-KC (many prompts) 임베딩 가중합, L2 normalized
   - `knn_1` : single prompt 임베딩

| Arg | Default | Description |
|---|---|---|
| `--encoder` | (required) | `profiler/models/` 하위 폴더 (downlaod by hf) |
| `--topic-set` | `statics2011-f2011` | 인덱스 파일명: `centroids/<encoder>_<topic-set>.npz` |
| `--statics-dir` | `$STATICS_DIR` | Statics2011 데이터셋에서 추출한 `problems.jsonl`, `kc_list.csv` 디렉토리 |
| `--method` | `centroid` | `centroid` / `knn_1` |
| `--instruction` | none | npz에 기록, `profiler.py run` 에서 재사용 |
| `--batch-size` | 32 | embedding model batch |
| `--device` | auto | GPU device |

| Arg | Default | Description |
|---|---|---|
| `--encoder` / `--topic-set` | | build와 동일하게 지정 |
| `--input` / `--output` | (required) | sentence jsonl / profile jsonl |
| `--field` | `sentence` | `sentence` / `prefixed` |
| `--instruction` | auto from .npz file | 기록값과 다르면 raise |
| `--tau` | 0.03 | softmax temperature |
| `--top-k` | 5 | profile에 기록할 상위 KC 수 |
| `--batch-size` | 32 | embedding model batch |
| `--device` | auto | GPU device |

```bash
cd profiler/
./setup.sh
export STATICS_DIR=...   # Statics2011 preprocessing outputs dir
uv run python profiler.py build --encoder Qwen3-Embedding-0.6B \
    --topic-set statics2011-f2011-knn --method knn_1 \
    --instruction <instruction>
uv run python profiler.py run --encoder Qwen3-Embedding-0.6B \
    --topic-set statics2011-f2011-knn --input <sents.jsonl> --output <profile.jsonl>
```

### Pipeline Evaluation (eval.py)
1. sanity check: in-sample classification
1. 5-fold test: n>=3 인 KC만 평가

| Group | Method | Description |
|---|---|---|
| - | `baseline` | weighted mean + cos centroid |
| A | `median` | element-wise median |
| | `trimmed_20` | 초기 centroid와의 cos 하위 20% 제외 후 재평균 |
| B | `gms` | global mean subtract 후 centroid |
| C | `hard_neg_10` | c − c_nearest |
| | `softhard_05` | c − 0.5*c_nearest |
| | `softhard_03` | c − 0.3*c_nearest |
| | `multihard_5_05` | c − 0.5*mean(top-5 neighbors) |
| | `multihard_5_03` | c − 0.3*mean(top-5 neighbors) |
| D | `knn_1` / `knn_3` / `knn_5` / `knn_7` | training prompt 와의 코사인 유사도 top-k |

#### Instruction Variants
| Symbol | Instruction |
|---|---|
| A | Classify the engineering statics knowledge component corresponding to this problem. |
| B | Given an engineering statics problem, retrieve the matching knowledge component label. |
| C | Identify the engineering statics concept used in this problem. |
| D | Encode the topic of this engineering statics problem. |
| E | Retrieve semantically similar text to this engineering statics problem. |

### Run The Full Pipeline
```bash
export STATICS_DIR=<path-to-statics2011-extractions>
./pipeline.sh <pdf> <output-prefix> <encoder>
```

## Experiment Results
top-n: GT 레이블이 top-n 예측 안에 존재함
uKC-1: 한 번이라도 top-1 으로 예측한 unique KC 수 (낮으면 collapsed)

Methods
- knn_1: NN 알고리즘과 동등, centroid 사용하지 않음
- median: element-wise median 으로 centroid 계산
- gms: global mean substraction; 전체 프롬프트의 임베딩 평균을 뺌 (anisotropy 완화)

### Top 10 of 5-fold test
| Instruction | Encoder | Method | top-1 | top-3 | top-5 | uKC top-1 | n |
|---|---|---|---:|---:|---:|---:|---:|
| C | Qwen3-Embedding-4B | knn_1 | 0.647 | 0.838 | 0.915 | 34/35 | 235 |
| B | F2LLM-v2-1.7B | knn_1 | 0.638 | 0.860 | 0.923 | 35/35 | 235 |
| B | F2LLM-v2-4B | knn_1 | 0.634 | 0.868 | 0.923 | 34/35 | 235 |
| A | F2LLM-v2-4B | knn_1 | 0.630 | 0.864 | 0.923 | 34/35 | 235 |
| C | F2LLM-v2-4B | knn_1 | 0.630 | 0.851 | 0.906 | 34/35 | 235 |
| D | F2LLM-v2-4B | knn_1 | 0.626 | 0.864 | 0.919 | 35/35 | 235 |
| A | F2LLM-v2-1.7B | knn_1 | 0.621 | 0.834 | 0.911 | 34/35 | 235 |
| B | Qwen3-Embedding-0.6B | knn_1 | 0.621 | 0.860 | 0.898 | 35/35 | 235 |
| E | F2LLM-v2-4B | knn_1 | 0.617 | 0.834 | 0.898 | 35/35 | 235 |
| B | Qwen3-Embedding-4B | knn_1 | 0.617 | 0.860 | 0.915 | 34/35 | 235 |

### Best per Encoder
| Instruction | Encoder | Method | top-1 | top-3 | top-5 | uKC top-1 | n |
|---|---|---|---:|---:|---:|---:|---:|
| C | Qwen3-Embedding-4B | knn_1 | 0.647 | 0.838 | 0.915 | 34/35 | 235 |
| B | F2LLM-v2-1.7B | knn_1 | 0.638 | 0.860 | 0.923 | 35/35 | 235 |
| B | F2LLM-v2-4B | knn_1 | 0.634 | 0.868 | 0.923 | 34/35 | 235 |
| B | Qwen3-Embedding-0.6B | knn_1 | 0.621 | 0.860 | 0.898 | 35/35 | 235 |
| B | F2LLM-v2-0.6B | median | 0.600 | 0.826 | 0.915 | 34/35 | 235 |
| E | harrier-oss-v1-0.6b | knn_1 | 0.587 | 0.804 | 0.889 | 33/35 | 235 |
| A | F2LLM-v2-330M | median | 0.579 | 0.830 | 0.902 | 34/35 | 235 |
| E | harrier-oss-v1-270m | median | 0.570 | 0.791 | 0.877 | 34/35 | 235 |
| B | F2LLM-v2-160M | median | 0.562 | 0.796 | 0.881 | 35/35 | 235 |

### Best per Method
| Instruction | Encoder | Method | top-1 | top-3 | top-5 | uKC top-1 | n |
|---|---|---|---:|---:|---:|---:|---:|
| C | Qwen3-Embedding-4B | knn_1 | 0.647 | 0.838 | 0.915 | 34/35 | 235 |
| C | F2LLM-v2-4B | median | 0.613 | 0.809 | 0.877 | 33/35 | 235 |
| B | F2LLM-v2-0.6B | gms | 0.591 | 0.826 | 0.889 | 35/35 | 235 |
| B | F2LLM-v2-4B | baseline | 0.591 | 0.838 | 0.898 | 35/35 | 235 |
