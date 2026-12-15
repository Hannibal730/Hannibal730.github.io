---
layout: paper-note
math: true
---

# 핵심 요약 {#summary}

![TCP 개요](./image-1.png){:width="840"}

*TCP 개요*

![TCP의 경로 예측과 제어 예측](./image-2.png){:width="840"}

*TCP의 경로 예측과 제어 예측*

TCP는 전방 카메라 영상과 주행 정보(차량 속도, 내비게이션 명령 및 목표 지점)를 각각 인코딩합니다. trajectory branch와 control branch는 이 입력 특징을 공유합니다.

- **trajectory branch** — Waypoint GRU가 미래 waypoint를 순서대로 예측합니다. 각 단계의 hidden state에는 해당 시점의 경로 정보가 담깁니다.
- **control branch** — 현재 시점에는 주행 정보로, 미래 시점에는 두 branch의 hidden state로 attention map을 만듭니다. 각 attention map은 현재 영상에서 해당 시점의 제어에 필요한 영역에 가중치를 부여합니다.
- **시간에 따른 갱신** — control branch는 가중합한 영상 특징과 현재 단계의 상태로 조향·가속·제동을 예측합니다. Temporal GRU는 제어 특징과 예측한 액션을 받아 다음 단계의 상태를 갱신합니다.

# 문제 정의 {#problem}

## 경로 예측과 직접 제어

정확한 경로를 예측해도 차량이 그 경로를 정확히 따라간다는 보장은 없습니다.

![경로 기반 방식과 직접 제어 방식 비교](./image-3.png){:width="840"}

*경로 기반 방식과 직접 제어 방식 비교*

- Trajectory-based 모델은 현재 카메라 이미지와 주행 정보를 바탕으로 미래 Waypoints를 예측합니다. 예측한 Waypoints를 실제 차량의 제어값으로 바꾸려면 PID Controller가 필요합니다. 이때 다음과 같은 문제가 발생할 수 있습니다.
    - 급격한 회전에서 PID가 경로를 정확히 추종하지 못할 수 있습니다.
    - 차량의 관성 때문에 원하는 방향으로 충분히 회전하지 못할 수 있습니다.
    - 경로 자체가 정확하더라도 실제 차량이 그 경로를 따라가지 못할 수 있습니다.
- Control-based 모델은 이미지에서 바로 Steering, Throttle, Brake를 예측합니다. 하지만 일반적인 Behavior Cloning 방식은 주변의 상황과 미래를 반영하기보다는, 그저 현재 상태에 대한 전문가의 제어값을 모방하는 데 집중합니다.
    - 미래의 위험 상황을 충분히 고려하지 못할 수 있습니다.
    - 각 시점의 제어값이 독립적으로 예측되면 제어가 불안정하거나 불연속적일 수 있습니다.

## TCP의 학습 목표

1. 미래 경로 예측의 장점과 직접 제어의 장점을 결합합니다.
2. 현재 시점뿐 아니라 미래 시점의 제어값까지 예측합니다.
3. 미래 시점마다 필요한 시각적 정보를 적절히 선택하도록 합니다.

# 방법론 {#method}

![TCP 전체 아키텍처](./image-4.png){:width="840"}

*TCP 전체 아키텍처*

## Separate modality encoders → Shared encoded features

TCP는 서로 다른 모달리티의 입력 데이터를 처리하기 위해 두 종류의 Encoder를 사용합니다.

- 입력 데이터
    - Image: 전방 카메라 이미지 $$i$$
    - Speed: 현재 차량 속도 $$v$$
    - Navigation Information $$g$$: 고수준 주행 명령(직진, 좌회전, 우회전 등) 및 목적지 좌표

- Encoder
  - Image Encoder: 카메라 이미지 → CNN(ResNet-34) → 이미지 특징 $$F$$
  - Measurement Encoder: 차량 속도와 내비게이션 정보 → MLP → Measurement Feature $$j_m$$

Trajectory Prediction과 Control Prediction은 서로 다른 작업이지만, 차량의 상태, 주변 도로, 장애물, 주행 방향 등 공통으로 필요한 정보가 존재합니다.

따라서 TCP는 두 Branch가 인코딩된 특징을 공유하면서 각 작업을 동시에 학습하는 Multi-task Learning(MTL) 구조를 사용합니다.

## Trajectory Planning Branch

Trajectory Branch는 아래 과정을 거쳐 미래 차량 waypoint를 예측합니다.

**입력 특징 구성**
{: .subsection-label}

Image Encoder에서 추출한 이미지 특징 $$F$$를 Average Pooling하고, Measurement Encoder에서 추출한 측정 특징 $$j_m$$과 결합해 미래 waypoint 예측용 특징 $$j_{traj}$$을 만듭니다.


$$
j^{traj}=[AvgPool(F),j_m]
$$


**Waypoint GRU에 입력하여 미래 Waypoints 순차적 예측**
{: .subsection-label}

구성한 특징 $$j^{traj}$$를 Waypoint GRU에 입력합니다.


$$
j^{traj}\rightarrow Waypoint\ GRU
$$


Waypoint GRU는 미래 Waypoints를 하나씩 순차적으로 예측합니다.


$$
wp_1,wp_2,\ldots,wp_K
$$


이때 각 미래 시점에 대응하는 Hidden State도 생성됩니다.


$$
h_1^{traj},h_2^{traj},\ldots,h_K^{traj}
$$


**Waypoints를 PID Controller에 전달하여 제어 액션 벡터 생성**
{: .subsection-label}

예측한 Waypoints를 바탕으로 연속된 Waypoints 사이의  벡터를 계산합니다. $$t=0$$일 때가 현재 시점입니다.


$$
wp_t=(x_t,y_t)
$$



$$
\Delta wp_t=wp_{t+1}-wp_t
$$


- 벡터의 크기 $$\|\Delta wp_t\|$$ → 목표 속도 계산 → Longitudinal PID → Throttle / Brake
- 벡터의 방향 $$\theta=\operatorname{atan2} (\Delta y,\Delta x)$$ → 목표 조향각 계산 → Lateral PID → Steering
    
    두 PID Controller에서 생성한 제어값을 하나의 제어 액션 벡터로 구성합니다.


$$
a^{traj}=
\begin{bmatrix}
steer\\
throttle\\
brake
\end{bmatrix}
\in\mathbb{R}^{3}
$$

    


## Multi-step Control Prediction Branch

기존 Control-based 모델은 현재 상태를 기반으로 현재 시점의 제어값만 예측합니다. 그러나 현재의 제어 액션은 미래의 차량 상태와 주변 환경에 영향을 미치므로, 현재 시점만 고려하는 방식에는 한계가 있습니다.

이를 개선하기 위해 TCP는 현재 시점부터 미래의 여러 시점까지 제어값을 예측하는 Multi-step Control Prediction 방식을 사용합니다.

$$
\pi_{\theta}^{multi}
=
(a_t,a_{t+1},...,a_{t+K})
$$

- $$a_t$$: 현재 시점의 제어값

- $$a_{t+1},\ldots,a_{t+K}$$: 미래 시점의 제어값

- $$K$$: 미래 예측 단계의 수

하지만 모델에 주어지는 센서 정보는 현재 시점의 정보뿐이므로, 미래 시점의 차량 상태와 주변 환경을 직접 관측할 수 없습니다.

TCP는 이러한 문제를 해결하기 위해 Temporal GRU를 사용합니다. Temporal GRU는 이전 시점의 특징과 예측된 제어 액션을 기반으로 자차와 주변 환경의 상태 변화를 내부 특징 공간에서 순차적으로 추론하는 역할을 수행합니다.

이를 위해 Control Branch는 각 시점의 제어 액션을 예측하고, 그 결과를 바탕으로 다음 시점의 Hidden State를 갱신하는 과정을 반복합니다.
구체적인 동작 과정은 다음과 같습니다.


**현재 시점의 제어 액션 예측**
{: .subsection-label}

먼저 시점 $$t$$의 제어 예측에 필요한 특징 벡터 $$j_t^{ctl}$$을 사용합니다. 이 특징 벡터는 Attention을 통해 추출한 이미지 특징과 해당 시점의 상태 정보를 결합하여 구성됩니다.

TCP는 현재 시점과 미래 시점에서 활용할 수 있는 정보가 다르므로, 특징 벡터를 구성하는 방식에도 차이가 있습니다.

- 현재 시점 ($$t=0$$): Attention을 통해 추출한 이미지 특징과 Measurement Feature를 결합합니다.

$$j_0^{ctl}=MLP([F_{att}^{0},j_m])$$

- 미래 시점 ($$t\geq1$$): Attention을 통해 추출한 이미지 특징과 Temporal GRU에서 생성한 Hidden State를 결합합니다.

$$j_t^{ctl}=MLP([F_{att}^{t},h_t^{ctl}])$$

Attention Map의 생성 방식과 이를 활용한 특징 벡터 $$j_t^{ctl}$$의 구체적인 구성 과정은 이후 Trajectory-guided Attention에서 자세히 설명합니다.

이렇게 구성된 특징 벡터 $$j_t^{ctl}$$을 Control Branch의 Policy Head에 입력하여 해당 시점의 제어 액션 $$a_t$$를 예측합니다. Policy Head는 모든 예측 시점에서 공유됩니다.

$$
j_t^{ctl} \rightarrow Policy\ Head \rightarrow a_t
$$


**Temporal GRU로 다음 Hidden State 갱신**
{: .subsection-label}

현재 특징과 예측 액션을 GRU에 입력하여 다음 시점의 Hidden State를 갱신합니다.


$$
(j_t^{ctl},a_t)\rightarrow GRU \rightarrow h_{t+1}^{ctl}
$$


**Trajectory-guided Attention 수행**
{: .subsection-label}

Multi-step Prediction을 수행하려면 미래의 각 시점마다 필요한 시각적 정보가 달라야 합니다.

예를 들어 다음과 같습니다.

- 현재 제어: 차량 바로 앞의 도로에 집중
- 가까운 미래의 제어: 가까운 회전 구간에 집중
- 먼 미래의 제어: 멀리 있는 도로와 교차로에 집중

그런데 기존의 단순한 이미지 특징 활용 방식으로는 미래 시점마다 서로 다른 이미지 영역을 선택하기 어렵습니다.

TCP는 이 문제를 Trajectory Branch로 해결합니다. Trajectory Branch가 미래 Waypoints를 예측하므로, 차량이 미래에 어느 위치에 있을지에 대한 정보를 얻을 수 있습니다.
TCP는 이러한 미래 경로 정보를 활용하여 Control Branch가 각 미래 시점의 제어 예측에 필요한 이미지 영역에 집중하도록 유도합니다.

이를 위해 Attention Map을 생성합니다. Attention Map은 Image Feature Map의 각 공간 위치에 중요도를 부여하는 가중치 맵입니다. 이를 통해 동일한 현재 이미지에서도 미래 시점마다 서로 다른 시각적 특징을 추출할 수 있습니다.
Attention Map을 생성하기 위해 먼저 각 Branch에서 미래 시점에 해당하는 Hidden State를 생성합니다.


① 두 Branch에서 미래 시점의 Hidden State 생성

| Hidden State | 포함하는 정보 | 생성 방법 |
| --- | --- | --- |
| $$h_t^{traj}$$ | 미래 시점의 경로 및 자차 위치와 관련된 정보 | Trajectory Branch의 Waypoint GRU |
| $$h_t^{ctl}$$ | 미래 시점의 주변 환경 및 자차 상태 변화에 관한 동적 정보 | Control Branch의 Temporal GRU |

여기서 중요한 점은 Trajectory Branch의 Hidden State가 단순히 Waypoint 좌표 자체는 아니라는 것입니다. 미래 경로를 순차적으로 예측하는 과정에서 생성된 내부 특징 표현입니다.

② 시점별 Attention Map 생성

TCP는 현재 시점과 미래 시점 모두 현재 카메라 이미지로부터 추출한 동일한 Feature Map $$F$$를 사용합니다.

하지만 두 시점이 각각 활용할 수 있는 정보가 다르기 때문에 Control Branch의 Attention Map을 서로 다른 방식으로 생성합니다.

- 현재 시점 ($$t=0$$): 실제로 관측한 카메라 이미지, 차량 속도 및 내비게이션 정보가 존재하므로 Measurement Feature $$j_m$$을 기반으로 초기 Attention Map을 생성합니다.
    
    현재 카메라 이미지에서 추출한 Feature Map $$F$$를 준비합니다.
    
    Measurement Encoder에서 차량 속도와 내비게이션 정보를 인코딩하여 Measurement Feature $$j_m$$을 생성합니다.
    
    Measurement Feature를 기반으로 초기 Attention Map을 생성합니다.
    

    $$
    w_0=MLP(j_m)
    $$

    
    Attention Map을 이미지 Feature Map에 적용하여 현재 제어 예측에 필요한 이미지 특징을 추출합니다.
    

    $$
    F_{att}^{0}=\sum_{i,j}\operatorname{Softmax}(w_0)_{i,j} F_{i,j}
    $$

    
    이후 추출한 이미지 특징과 Measurement Feature를 결합하여 초기 제어 특징을 구성합니다.
    

    $$
    j_0^{ctl}=MLP([F_{att}^{0},j_m])
    $$

    
    초기 제어 특징을 Policy Head에 입력하여 현재 시점의 제어 액션을 예측합니다.
    

    $$
    a_0=PolicyHead(j_0^{ctl})
    $$

    
    초기 제어 특징과 예측한 제어 액션을 Temporal GRU에 입력하여 첫 번째 미래 시점의 Hidden State를 생성합니다.
    

    $$
    h_1^{ctl}=GRU([j_0^{ctl},a_0],h_0^{ctl})
    $$


- 미래 시점 ($$t\geq1$$): 미래 시점의 이미지와 측정 정보를 직접 관측할 수 없으므로, 두 Branch의 GRU를 통해 생성한 Hidden State를 기반으로 Attention Map을 생성합니다.
    - Trajectory Branch는 미래에 자차가 위치할 가능성이 있는 곳에 관한 정보를 제공합니다.
    - Control Branch는 해당 미래 시점의 환경과 자차 상태에 관한 정보를 제공합니다.

    첫 번째 미래 시점부터는 Control Branch의 Temporal GRU에서 생성한 Hidden State와 Trajectory Branch의 Waypoint GRU에서 생성한 Hidden State를 함께 활용할 수 있습니다.
    
    따라서 두 Hidden State를 결합하여 미래 시점에 대응하는 Attention Map $$w_t$$를 생성합니다.
    

    $$
    w_t=MLP([h_t^{traj},h_t^{ctl}])
    $$

    

    $$
    w_t\in\mathbb{R}^{1\times H\times W}
    $$

    
    여기서 $$H,W$$는 Image Encoder가 추출한 이미지 Feature Map의 공간적 크기입니다. 즉, Attention Map은 이미지의 각 공간 위치에 얼마만큼의 중요도를 부여할지 나타내는 가중치 맵입니다.
    

    ![시점별 어텐션 예시 1](./image-5.png){:width="840"}

    *시점별 어텐션 예시 1*

    ![시점별 어텐션 예시 2](./image-6.png){:width="840"}

    *시점별 어텐션 예시 2*

    각 시점의 Attention Map이 서로 다른 영역에 집중하는 것을 확인할 수 있습니다.

    이렇게 Control Branch는 미래의 각 시점에 필요한 이미지 특징을 추출하기 위해 Trajectory Branch와 협업합니다. 결과적으로 미래의 차량 위치와 관련된 정적인 도로 정보(차선, 도로 경계 등)를 활용하면서 Temporal Module이 제공하는 동적 정보까지 결합할 수 있습니다.

③ Attention Map을 이용해 이미지 Feature Map 재구성

![어텐션을 적용한 이미지 특징](./image-7.png){:width="650"}

*어텐션을 적용한 이미지 특징*

이제 생성된 Attention Map을 Image Encoder의 출력인 $$F$$에 적용합니다.

여기서 중요한 점은 새로운 미래 카메라 이미지를 사용하는 것이 아니라, 현재 시점에 입력받았던 이미지의 Feature Map을 다시 활용한다는 것입니다.

먼저 Attention Map에 Softmax를 적용하여 공간 위치별 가중치를 정규화합니다.


$$
A_t=Softmax(w_t)
$$


그다음 정규화된 Attention Map을 이미지 Feature Map $$F$$에 적용합니다.


$$
F_{att}^{t}
=
\sum_{i,j} A_t(i,j)F(i,j)
$$


이 연산은 각 공간 위치의 이미지 특징에 Attention 가중치를 적용하고, 이를 합산하는 과정입니다.

결과적으로 미래 시점의 제어 예측에 중요한 이미지 특징을 추출합니다.

④ 이미지 특징과 Control Branch Hidden State 결합

Attention을 통해 추출한 이미지 특징만으로는 충분하지 않습니다.

이미지 특징은 도로 경계, 차선 등 공간적인 정보를 제공하지만, 차량과 주변 객체의 움직임 같은 동적 정보는 Temporal GRU의 Hidden State가 담당하기 때문입니다.

따라서 두 정보를 다시 결합합니다.


$$
j_t^{ctl}
=
MLP([F_{att}^{t},h_t^{ctl}])
$$


정리하면 아래와 같습니다.


$$
j^{\mathrm{ctl}}_t=
\mathrm{MLP}\bigl(
\mathrm{Concat}[
\mathrm{Sum}(\mathrm{Softmax}(w_t)F),
h^{\mathrm{ctl}}_t
]\bigr)
$$


이렇게 생성된 $$j_t^{ctl}$$은 다음 두 가지 정보를 모두 포함합니다.

- $$F_{att}^{t}$$: Attention으로 추출한 이미지의 정적 정보
- $$h_t^{ctl}$$: Temporal GRU가 추론한 동적 정보

논문에서는 이를 환경과 자차의 정적·동적 정보를 포함하는 Informative Representation Feature라고 설명합니다.

⑤ 다음 시점의 제어 액션 예측

이제 생성된 $$j_t^{ctl}$$을 Control Branch의 Policy Head에 입력합니다.


$$
a_t^{ctl}=PolicyHead(j_t^{ctl})
$$


Policy Head는 모든 미래 시점에서 공유되는 네트워크입니다.

이렇게 예측된 $$a_t^{ctl}$$는 두 가지 역할을 합니다.

1. 해당 미래 시점의 제어 액션으로 사용됩니다.
2. 다음 시점의 상태를 추론하기 위해 Temporal GRU에 다시 입력됩니다.

⑥ 다음 시점으로 반복

현재 특징 $$j_t^{ctl}$$과 예측 액션 $$a_t$$를 Temporal GRU에 입력하여 다음 Hidden State를 생성합니다.


$$
h_{t+1}^{ctl}
=
GRU([j_t^{ctl},a_t^{ctl}])
$$


한편 Trajectory Branch에서도 다음 시점의 Hidden State $$h_{t+1}^{traj}$$를 얻습니다. 이 두 은닉 상태를 결합해 다음 시점의 Attention Map을 생성합니다.

아래 그림처럼 각 시점마다 다른 attention map으로 이미지 정보를 모으고, 그 정보를 Temporal GRU의 상태와 결합해 해당 시점의 행동을 예측합니다.

![미래 시점별 제어 예측 과정](./image-8.png){:width="840"}

*미래 시점별 제어 예측 과정*

이 과정을 반복하여 미래 각 시점의 이미지 특징과 제어 액션을 순차적으로 예측합니다. 다만 이 과정은 실제 CARLA 환경을 직접 시뮬레이션하는 것은 아닙니다. GRU의 잠재 특징을 이용해 환경과 차량의 동적 변화를 암묵적으로 모델링하는 것입니다.


## Loss Design

TCP는 Trajectory Branch와 Control Branch를 동시에 학습하는 Multi-task Learning 구조이므로, 두 Branch에 대한 Loss를 각각 정의하고 이를 결합하여 전체 모델을 학습합니다.

논문에서는 Total Loss를 크게 세 가지로 구분합니다.

| Loss | 역할 |
| --- | --- |
| $$L_{traj}$$ | 예측한 미래 경로가 Expert의 경로와 유사하도록 학습 |
| $$L_{ctl}$$ | 현재 및 미래 제어 예측이 Expert의 제어 예측과 유사하도록 학습 |
| $$L_{aux}$$ | 차량 속도 및 기대 누적 보상 예측을 통해 특징 표현의 학습을 보조 |

전체 Loss는 다음과 같습니다.


$$
L=\lambda_{traj}L_{traj}+\lambda_{ctl}L_{ctl}+\lambda_{aux}L_{aux}
$$


**Trajectory Planning Loss $$L_{traj}$$**
{: .subsection-label}

Trajectory Branch에서는 다음 두 가지를 학습합니다.

- 예측한 미래 Waypoint가 Expert의 미래 Waypoint와 가까워지도록 학습합니다.
- Trajectory Branch의 내부 특징이 Expert의 내부 특징과 유사해지도록 학습합니다.


$$
L_{traj}=\underbrace{\sum_{t=1}^{K}\|wp_t-\hat{wp}_t\|_1}_{\text{Waypoint Loss}}+\underbrace{\lambda_F L_F(j_0^{traj},j_0^{Expert})}_{\text{Feature Loss}}
$$


| 기호 | 의미 |
| --- | --- |
| $$wp_t$$ | 모델이 예측한 미래 Waypoint |
| $$\hat{wp}_t$$ | Expert의 실제 미래 Waypoint |
| $$K$$ | 미래 예측 단계의 수 |
| $$j_0^{traj}$$ | Trajectory Branch의 현재 시점 특징 |
| $$j_0^{Expert}$$ | Expert 모델의 현재 시점 특징 |
| $$L_F$$ | 두 특징 사이의 L2 거리 |
| $$\lambda_F$$ | Feature Loss의 가중치 |

- Waypoint Loss (L1 Loss)
    
    예측한 Waypoint 좌표와 Expert Waypoint 좌표 사이의 차이를 계산하고, 이를 모든 미래 예측 시점에 대해 합산합니다.
    

    $$
    |wp_t-\hat{wp}_t|_1=|x_t-\hat{x}_t|+|y_t-\hat{y}_t|
    $$

    
- Feature Loss (L2 Distance)
    
    Waypoint 좌표뿐만 아니라 모델 내부에서 생성한 특징도 Expert의 특징과 유사하도록 학습합니다.
    

    $$
    L_F(j_0^{traj},j_0^{Expert})
    $$

    

TCP에서 사용하는 Expert는 Roach라는 강화학습 기반 자율주행 모델입니다. Roach는 학습 데이터를 수집할 때 도로, 차선, 주변 차량, 보행자, 신호등 등의 정보를 BEV 형태로 제공받습니다. 이를 Privileged Information이라고 합니다.

TCP는 이러한 정보를 직접 입력받지 않더라도 Expert의 내부 특징을 모방하도록 학습할 수 있습니다. 이는 일종의 Knowledge Distillation에 해당합니다.

즉, Trajectory Branch는 Expert의 최종 경로뿐만 아니라 경로를 예측하는 데 도움이 되는 내부 특징 표현까지 학습합니다.


**Control Prediction Loss $$L_{ctl}$$**
{: .subsection-label}

Control Branch에서는 현재 시점과 미래 시점의 제어 액션을 모두 학습합니다.

Trajectory Loss와 달리, Control Prediction Loss에서는 액션값을 단순한 L1 또는 L2 Loss로 비교하지 않습니다.

제어 액션을 Beta Distribution으로 모델링하고, Expert의 분포와 모델이 예측한 분포 사이의 KL Divergence를 계산합니다.


$$
\begin{aligned}
L_{ctl}={}&D_{KL}(\mathrm{Beta}(a_0)|\mathrm{Beta}(\hat a_0))\\
&+\frac{1}{K}\sum_{t=1}^{K}D_{KL}(\mathrm{Beta}(a_t)|\mathrm{Beta}(\hat a_t))\\
&+\lambda_F L_F(j_0^{ctl},j_0^{Expert})\\
&+\frac{1}{K}\sum_{t=1}^{K}L_F(j_t^{ctl},j_t^{Expert})
\end{aligned}
$$


| Loss 구성 요소 | 역할 |
| --- | --- |
| 첫 번째 항 | 현재 제어 액션에 대한 Loss |
| 두 번째 항 | 미래 제어 액션에 대한 Loss |
| 세 번째 항 | 현재 시점의 Feature Loss |
| 네 번째 항 | 미래 시점의 Feature Loss |

**Beta Distribution**
{: .subsection-label}

TCP의 Control Policy Head는 제어 액션을 나타내는 Beta Distribution의 파라미터를 예측합니다. Beta Distribution은 0과 1 사이에서 정의되는 연속 확률분포입니다.

제어값을 확률분포로 표현하면 특정 액션값 하나뿐만 아니라 액션의 확률적 특성도 표현할 수 있습니다.


$$
X\sim\mathrm{Beta}(\alpha,\beta)
$$


확률분포의 형태는 두 파라미터에 의해 결정되며, 분포의 평균은 다음과 같습니다.


$$
\mathbb{E}[X]=\frac{\alpha}{\alpha+\beta}
$$


**KL Divergence**
{: .subsection-label}

TCP에서는 모델이 예측한 제어 분포와 Expert의 제어 분포를 비교합니다. 학습 과정에서는 이 값이 작아지도록 Control Branch의 파라미터를 최적화합니다.


$$
D_{KL}(\mathrm{Beta}(a_t)|\mathrm{Beta}(\hat a_t))
$$


**현재와 미래의 Control Loss**
{: .subsection-label}

논문에서는 현재 시점의 Loss와 미래 시점의 Loss를 구분합니다.

- 현재 시점의 Loss


    $$
    D_{KL}(\mathrm{Beta}(a_0)|\mathrm{Beta}(\hat a_0))
    $$


- 미래 시점의 Loss


    $$
    \frac{1}{K}\sum_{t=1}^{K}D_{KL}(\mathrm{Beta}(a_t)|\mathrm{Beta}(\hat a_t))
    $$


미래 액션 예측은 현재 제어를 결정할 때 미래 상황을 고려하도록 학습하는 역할을 합니다.

여기서 중요한 점은 미래 시점의 Loss를 단순히 합산하지 않고 평균을 구한다는 것입니다.

TCP에서는 $$K=4$$이므로 각 시점의 상대적인 가중치는 다음과 같습니다.

| 시점 | 가중치 |
| --- | --- |
| 현재 시점 ($$t=0$$) | 1.00 |
| 첫 번째 미래 시점 ($$t=1$$) | 0.25 |
| 두 번째 미래 시점 ($$t=2$$) | 0.25 |
| 세 번째 미래 시점 ($$t=3$$) | 0.25 |
| 네 번째 미래 시점 ($$t=4$$) | 0.25 |

현재 시점의 가중치는 개별 미래 시점의 4배입니다. 미래 시점 전체의 가중치 합은 1입니다. 현재 시점의 최종 제어 액션을 해야 하기 때문에 현재 시점에 더 높은 비중을 부여합니다.

**Feature Loss**
{: .subsection-label}

Control Branch도 Trajectory Branch처럼 Expert의 내부 특징을 모방하도록 학습합니다.

Trajectory Branch와의 차이점은 현재 시점뿐 아니라 미래 시점에도 Feature Loss를 적용한다는 것입니다.


$$
L_F(j_t^{ctl},j_t^{Expert})
$$


$$j_t^{ctl}$$은 Temporal GRU와 Trajectory-guided Attention을 통해 구성한 제어 예측용 특징입니다. 따라서 Feature Loss는 미래 시점에 대해 추론한 내부 특징이 Expert의 해당 시점 특징과 유사해지도록 유도합니다.

이러한 학습을 통해 Temporal GRU가 미래의 환경과 자차 상태에 관한 유용한 정보를 담도록 유도할 수 있습니다. 단, 내부 특징이 실제 환경 상태를 정확하게 복원한다는 것을 보장하는 것은 아닙니다.


**Auxiliary Loss**
{: .subsection-label}

TCP는 경로 및 제어 예측 이외에 두 가지 Auxiliary Task(보조 작업)를 추가합니다.

- Speed Prediction
    
    이미지 특징을 활용하여 현재 자차의 속도를 예측합니다.
    
    실제 차량 속도가 이미 Measurement Encoder에 입력되는데도 Speed Prediction을 수행하는 이유는, 이미지 특징 자체에도 차량 상태를 추정하는 데 유용한 정보가 포함되도록 학습하기 위해서입니다.
    


$$
L_{speed}=|\hat v-v|
$$


- Value Prediction
    
    Expert인 Roach가 추정한 기대 누적 보상(Expected Return)을 예측합니다.
    
    여기서 Value는 강화학습에서 사용하는 가치 함수와 관련된 값입니다. 단순히 다음 시점의 보상이나 차량 속도를 의미하지 않습니다.
    


$$
L_{value}=|\hat V-V^{Expert}|_2^2
$$


Speed Loss와 Value Loss의 가중합이 Auxiliary Loss가 됩니다.


$$
L_{aux}=\lambda_{speed}L_{speed}+\lambda_{value}L_{value}
$$



## Output Fusion

![상황에 따른 출력 결합](./image-9.png){:width="400"}

*상황에 따른 출력 결합*

앞서 설명한 두 Branch에서는 서로 다른 방식으로 제어 액션을 생성합니다.

| Branch | 제어 액션 생성 방법 | 출력 |
| --- | --- | --- |
| Trajectory Branch | Waypoint 예측 후 PID Controller 사용 | $$a^{traj}$$ |
| Control Branch | Policy Head를 통한 직접 제어 예측 | $$a^{ctl}$$ |

두 액션은 최종적으로 Steering, Throttle, Brake로 구성되는 동일한 형태의 제어 신호로 표현할 수 있습니다.


$$
a^{traj}=\begin{bmatrix}
steer^{traj}\\
throttle^{traj}\\
brake^{traj}
\end{bmatrix}
$$



$$
a^{ctl}=\begin{bmatrix}
steer^{ctl}\\
throttle^{ctl}\\
brake^{ctl}
\end{bmatrix}
$$


TCP는 두 Branch의 장점을 활용하기 위해 Situation-based Fusion을 수행합니다.

**주행 상황에 따른 Branch 선택**
{: .subsection-label}

논문에서는 차량의 회전 여부를 기준으로 어떤 Branch에 더 높은 가중치를 부여할지 결정합니다.

| 주행 상황 | 더 높은 가중치를 부여하는 Branch |
| --- | --- |
| 비회전 (Trajectory Specialized) | Trajectory Branch |
| 회전 (Control Specialized) | Control Branch |

이렇게 구분하는 이유는 논문에서 기존 두 방식의 실패 사례를 분석한 결과, Trajectory-based 방식이 회전 상황에서 상대적으로 취약하고 Control-based 방식이 주변 차량과의 충돌에 상대적으로 취약하다는 점을 관찰했기 때문입니다.

**회전 여부 판단**
{: .subsection-label}

논문 Supplementary Section B에서 제시한 구체적인 판단 기준은 다음과 같습니다.

최근 1초 동안의 Steering 액션 이력을 수집합니다.


$$
S=\{s_1,s_2,\ldots,s_N\}
$$


각 Steering 값의 절댓값을 계산합니다.


$$
|s_1|,|s_2|,\ldots,|s_N|
$$


이 중 절댓값이 0.1을 초과하는 값이 전체의 절반 이상이면 회전 상황으로 판단합니다.


$$
r=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}(|s_i|>0.1)
$$



$$
\text{Situation}=\begin{cases}
\text{Control Specialized},&r\geq0.5\\
\text{Trajectory Specialized},&r<0.5
\end{cases}
$$


즉, 내비게이션 명령이 좌회전이나 우회전인지를 직접 기준으로 사용하는 것이 아니라, 최근 Steering 이력을 기준으로 실제 차량이 회전 중인지를 판단합니다.

**두 Branch의 제어 액션 결합**
{: .subsection-label}

논문에서는 Fusion Weight인 $$\alpha$$를 정의합니다. 더 적합하다고 판단한 Branch에 $$1-\alpha$$의 가중치를 부여하고, 나머지 Branch에 $$\alpha$$의 가중치를 부여합니다.


$$
\alpha\in[0,0.5]
$$


- 비회전 상황 (Trajectory Specialized)


$$
a=\alpha a^{ctl}+(1-\alpha)a^{traj}
$$


- 회전 상황 (Control Specialized)


$$
a=\alpha a^{traj}+(1-\alpha)a^{ctl}
$$



# 실험 및 결과 {#results}

## Table 1. State-of-the-art Comparison

| 항목 | 내용 |
| --- | --- |
| 실험 목표 | TCP와 기존 자율주행 SOTA 모델의 성능 비교 |
| 실험 세팅 | CARLA Leaderboard, 8개 Town에서 수집한 42만 개 데이터로 학습 |
| 결과 요약 | TCP-Ens 75.137점, TCP 69.714점으로 기존 모델인 LAV(61.846점), Transfuser(61.181점)를 능가 |
| 인사이트 | 단일 카메라만으로도 다중 카메라와 LiDAR를 사용하는 기존 모델보다 높은 Driving Score를 달성 |

![Table 1. State-of-the-art Comparison](./image-10.png){:width="840"}

*Table 1. State-of-the-art Comparison*

## Table 2. Control vs. Trajectory

| 항목 | 내용 |
| --- | --- |
| 실험 목표 | Control-based 방식과 Trajectory-based 방식의 장단점 분석 |
| 실험 세팅 | 동일한 Encoder 및 Auxiliary Task를 사용하고 출력 Head와 Loss만 다르게 구성. **TurnRatio**: 해당 유형의 사고·위반 중 차량이 **회전 중일 때** 발생한 비율입니다. 예를 들어 50%라면 그 유형의 사건 절반이 회전 상황에서 발생했다는 뜻입니다. |
| 결과 요약 | Control-Only는 차량 충돌에 취약하고, Trajectory-Only는 도로 구조물 충돌, 도로 이탈, 주행 정체에 취약 |
| 인사이트 | 두 방식은 상호 보완적인 특성을 가지므로 결합할 필요가 있음 |

![Table 2. Control vs. Trajectory](./image-11.png){:width="840"}

*Table 2. Control vs. Trajectory*

## Table 3. Component Ablation Study

| 항목 | 내용 |
| --- | --- |
| 실험 목표 | TCP를 구성하는 각 핵심 기술의 성능 기여도 검증 |
| 실험 세팅 | Control-Only 모델에 각 구성 요소를 순차적으로 추가 |
| 결과 요약 | Driving Score가 32.45점에서 57.01점으로 향상 |
| 인사이트 | Multi-step Control Prediction, Trajectory-guided Attention, Output Fusion 모두 성능 향상에 기여 |

![Table 3. Component Ablation Study](./image-12.png){:width="400"}

*Table 3. Component Ablation Study*

## Table 4. Multi-task Learning vs. Ensemble

| 모델 | 내용 |
| --- | --- |
| Ensemble | Control-Only와 Trajectory-Only를 별도 모델로 각각 실행한 뒤, 두 모델의 출력을 결합합니다. |
| MTL | trajectory와 control을 한 모델에서 함께 학습하지만, 두 Branch 사이에 TCP식 안내·상호작용은 없습니다. Control Branch는 현재 시점의 제어만 예측합니다. |
| TCP-SB | TCP처럼 trajectory와 multi-step control을 함께 다루지만, 두 Branch가 각각 별도의 인코더를 사용합니다. |
| TCP | 두 Branch가 인코더를 공유하고, trajectory 예측이 미래 시점별 control 예측을 안내합니다. |
| TCP-Ens | TCP와 TCP-SB를 각각 실행한 뒤 결과를 결합한 앙상블입니다. |

| 항목 | 내용 |
| --- | --- |
| 실험 목표 | Multi-task Learning과 Ensemble의 성능 및 연산 효율성 비교 |
| 실험 세팅 | Ensemble, MTL, TCP-SB, TCP, TCP-Ens 비교. Fusion Weight는 0.3으로 고정 |
| 결과 요약 | TCP-Ens가 가장 높은 성능을 달성하지만, TCP는 상대적으로 적은 연산량으로 높은 성능을 달성 |
| 인사이트 | 독립적인 모델을 결합하는 것보다 특징을 공유하고 Branch 간 상호작용을 수행하는 방식이 효율적 |

![Table 4. Multi-task Learning vs. Ensemble](./image-13.png){:width="400"}

*Table 4. Multi-task Learning vs. Ensemble*

## Figure 5. Situation-based Fusion Weight

| 항목 | 내용 |
| --- | --- |
| 실험 목표 | Fusion Weight가 Driving Score에 미치는 영향 분석 |
| 실험 세팅 | 다양한 Fusion Weight $$\alpha$$ 에 대해 각각 3회 실험하고 Box Plot으로 비교 |
| 결과 요약 | $$\alpha=0$$으로 특정 Branch만 사용하는 방식은 낮은 성능을 보이며, 두 Branch를 결합할 때 더 좋은 성능을 보임 |
| 인사이트 | 단순히 상황별로 하나의 Branch를 선택하는 것보다 두 Branch의 출력을 적절하게 결합하는 것이 효과적 |

다만 역방향 가중치로 결합하는 경우에도 비교적 양호한 성능을 보였습니다. 이는 회전 여부만을 사용하는 상황 판단 기준이 다소 단순하다는 한계를 보여줍니다.

![Figure 5. Situation-based Fusion Weight](./image-14.png){:width="400"}

*Figure 5. Situation-based Fusion Weight*

# 한계 {#limitations}

## Rule-based Output Fusion의 한계

> A detailed and elaborate situation based fusion scheme is based on rules which may require a large number of experiments and specific prior knowledge. A more general or a learning-based adaptive fusion scheme may be a possible future direction.

## 단일 카메라의 제한된 시야

> The first scenario happens when other vehicles initially outside the ego agent’s front view rushes into the path with a high speed. It causes a delayed collision when an emergent braking fails. It is because of the limited view of our single camera, hence a straightforward future direction is to add multi-view cameras or a LiDAR input to our agent.

## 주변 차량의 미래 경로 예측 부족

> Another kind of failures is that the ego agent fails to predict the possible trajectory of other vehicles, resulting in blocking or collisions. Thus explicitly making trajectory predictions of other vehicles and combining it with our trajectory branch is also an interesting direction to further boost the ability of generalization as demonstrated in LAV [3] and LBW [15].

## 실제 도로 환경 적용의 한계

> Despite such improvement, we fully understand that our work is by no means perfect and still has many challenges when it comes to real-world application. Our model is trained and tested in the simulator, directly deploying it in the real world will lead to possible traffic accidents which may cause negative societal impacts.
