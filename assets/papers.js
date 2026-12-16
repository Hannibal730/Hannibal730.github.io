
    const papers = [
      [1,'E2E 기초','End-to-end Autonomous Driving: Challenges and Frontiers','자율주행 패러다임 및 연구 동향',['Survey','End-to-End Driving','Driving Policy Evaluation'],2023,'2306.16927','e2e-driving-survey'],
      [2,'E2E 기초','DAgger','오차 누적 및 Dataset Aggregation',['Imitation Learning','Dataset Aggregation','Covariate Shift'],2010,'1011.0686','dagger'],
      [3,'E2E 기초','Lift, Splat, Shoot (LSS)','2D 이미지의 3D 공간 투영',['BEV','Depth Distribution','BEV Pooling'],2020,'2008.05711','lift-splat-shoot'],
      [4,'E2E 기초','BEVFormer','시공간 BEV Feature 생성',['BEV Query','Spatial Cross-Attention','Temporal Self-Attention'],2022,'2203.17270','bevformer'],
      [5,'E2E 기초','TransFuser','카메라·LiDAR 융합 및 E2E Planning',['Camera–LiDAR Fusion','Multi-Scale Transformer','Waypoint Prediction'],2022,'2205.15997','transfuser'],
      [6,'E2E 기초','TCP (Trajectory-guided Control Prediction)','궤적 예측과 직접 제어의 차이 및 결합, Policy Head 설계',['Waypoint Prediction','Direct Control','Trajectory-guided Attention'],2022,'2206.08129','tcp'],
      [7,'E2E 기초','UniAD','인지·예측·계획의 통합 학습',['Task Queries','Motion Forecasting','Occupancy Prediction','Planning'],2022,'2212.10156','uniad'],
      [8,'E2E 기초','VAD','벡터 기반 환경 표현과 경량화',['Vectorized Scene Representation','Planning Constraints'],2023,'2303.12077','vad'],
      [9,'E2E 기초','BEV-Planner','기존 E2E 모델 및 평가 방식의 한계',['Ego Status','Open-Loop Evaluation','Dataset Bias'],2023,'2312.03031','bev-planner'],
      [10,'E2E 기초','Bench2Drive','데이터 수집 및 폐루프 평가',['CARLA','Closed-Loop Evaluation','Multi-Ability Benchmark'],2024,'2406.03877','bench2drive'],
      [11,'WM 기초','Auto-Encoding Variational Bayes (VAE)','확률적 잠재 공간의 수학적 원리',['Latent Variables','ELBO','Reparameterization Trick'],2013,'1312.6114','vae'],
      [12,'WM 기초','World Models','World Model의 기본 아키텍처',['VAE','MDN-RNN','Controller'],2018,'1803.10122','world-models'],
      [13,'WM 기초','PlaNet','행동 조건부 확률적 상태 전이',['RSSM','Latent-Space Planning','Latent Overshooting'],2018,'1811.04551','planet'],
      [14,'WM 기초','Dreamer','잠재 공간에서의 가상 경험 및 정책 학습',['Latent Imagination','Actor-Critic','Model-based RL'],2019,'1912.01603','dreamer'],
      [15,'Driving WM','MILE','World Model과 모방 학습의 결합',['Model-based Imitation Learning','Latent Rollout','BEV'],2022,'2210.07729','mile'],
      [16,'Driving WM','OccWorld','미래 공간 점유 상태와 자차 움직임 예측',['3D Occupancy','Scene Tokenization','Ego-Motion Prediction'],2023,'2311.16038','occworld'],
      [17,'Driving WM','Drive-OccWorld','행동에 따른 미래 환경 예측 및 Planning',['Action Conditioning','4D Occupancy Forecasting','Occupancy Flow'],2024,'2408.14197','drive-occworld'],
      [18,'Driving WM','Mitigating Covariate Shift in Imitation Learning for Autonomous Vehicles Using Latent Space Generative World Models','가상 잠재 상태를 활용한 정책 및 복구 학습',['Covariate Shift','Latent State Sampling','Recovery Learning'],2024,'2409.16663','mitigating-covariate-shift'],
      [19,'WAM','DriveWAM','미래 영상과 행동의 공동 생성',['Video-Action Joint Generation','Video Diffusion Prior','Autoregressive Rollout'],2026,'2605.28544','drivewam'],
      [20,'WAM','SimWAM','학습 시 미래 예측 및 추론 시 미래 생성 생략',['Joint Flow Matching','Training-Time Video Prediction','Action-Only Inference'],2026,'2608.07468','simwam'],
      [21,'WAM','TrajWAM','궤적 조건부 미래 환경 학습 및 CARLA 평가',['Trajectory Conditioning','Future BEV Features','Auxiliary Supervision'],2026,'2611.24192','trajwam'],
      [22,'WAM','CLoSe-WAM','WAM의 자기 교정 및 Covariate Shift 완화',['Closed-Loop Self-Correction','Recovery Demonstrations','Counterfactual Pairs','Online Calibration'],2026,'2612.05381','close-wam']
    ].map(([id,category,title,goal,tags,year,arxiv,slug]) => ({id,category,title,goal,tags,year,arxiv,slug}));

const bibliography = {
  "2306.16927": {
    "fullTitle": "End-to-end Autonomous Driving: Challenges and Frontiers",
    "authors": "Li Chen, Penghao Wu, Kashyap Chitta, Bernhard Jaeger, Andreas Geiger, Hongyang Li",
    "venue": "IEEE TPAMI 2024",
    "source": "https://hub.hku.hk/handle/10722/351368"
  },
  "1011.0686": {
    "fullTitle": "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning",
    "authors": "Stephane Ross, Geoffrey J. Gordon, J. Andrew Bagnell",
    "venue": "AISTATS 2011",
    "source": "https://arxiv.org/abs/1011.0686"
  },
  "2008.05711": {
    "fullTitle": "Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly Unprojecting to 3D",
    "authors": "Jonah Philion, Sanja Fidler",
    "venue": "ECCV 2020",
    "source": "https://arxiv.org/abs/2008.05711"
  },
  "2203.17270": {
    "fullTitle": "BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers",
    "authors": "Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, Tong Lu, Qiao Yu, Jifeng Dai",
    "venue": "ECCV 2022",
    "source": "https://arxiv.org/abs/2203.17270"
  },
  "2205.15997": {
    "fullTitle": "TransFuser: Imitation with Transformer-Based Sensor Fusion for Autonomous Driving",
    "authors": "Kashyap Chitta, Aditya Prakash, Bernhard Jaeger, Zehao Yu, Katrin Renz, Andreas Geiger",
    "venue": "IEEE TPAMI 2023",
    "source": "https://github.com/autonomousvision/transfuser/blob/2022/README.md"
  },
  "2206.08129": {
    "fullTitle": "Trajectory-guided Control Prediction for End-to-end Autonomous Driving: A Simple yet Strong Baseline",
    "hasNotes": true,
    "authors": "Penghao Wu, Xiaosong Jia, Li Chen, Junchi Yan, Hongyang Li, Yu Qiao",
    "venue": "NeurIPS 2022",
    "source": "https://arxiv.org/abs/2206.08129"
  },
  "2212.10156": {
    "fullTitle": "Planning-oriented Autonomous Driving",
    "authors": "Yihan Hu, Jiazhi Yang, Li Chen, Keyu Li, Chonghao Sima, Xizhou Zhu, Siqi Chai, Senyao Du, Tianwei Lin, Wenhai Wang, Lewei Lu, Xiaosong Jia, Qiang Liu, Jifeng Dai, Yu Qiao, Hongyang Li",
    "venue": "CVPR 2023",
    "source": "https://arxiv.org/abs/2212.10156"
  },
  "2303.12077": {
    "fullTitle": "VAD: Vectorized Scene Representation for Efficient Autonomous Driving",
    "authors": "Bo Jiang, Shaoyu Chen, Qing Xu, Bencheng Liao, Jiajie Chen, Helong Zhou, Qian Zhang, Wenyu Liu, Chang Huang, Xinggang Wang",
    "venue": "ICCV 2023",
    "source": "https://arxiv.org/abs/2303.12077"
  },
  "2312.03031": {
    "fullTitle": "Is Ego Status All You Need for Open-Loop End-to-End Autonomous Driving?",
    "authors": "Zhiqi Li, Zhiding Yu, Shiyi Lan, Jiahan Li, Jan Kautz, Tong Lu, Jose M. Alvarez",
    "venue": "CVPR 2024",
    "source": "https://arxiv.org/abs/2312.03031"
  },
  "2406.03877": {
    "fullTitle": "Bench2Drive: Towards Multi-Ability Benchmarking of Closed-Loop End-To-End Autonomous Driving",
    "authors": "Xiaosong Jia, Zhenjie Yang, Qifeng Li, Zhiyuan Zhang, Junchi Yan",
    "venue": "NeurIPS 2024 · Datasets and Benchmarks",
    "source": "https://arxiv.org/abs/2406.03877"
  },
  "1312.6114": {
    "fullTitle": "Auto-Encoding Variational Bayes",
    "authors": "Diederik P Kingma, Max Welling",
    "venue": "ICLR 2014",
    "source": "https://dblp.org/rec/journals/corr/KingmaW13.html"
  },
  "1803.10122": {
    "fullTitle": "World Models",
    "authors": "David Ha, Jürgen Schmidhuber",
    "venue": "arXiv 2018",
    "source": "https://arxiv.org/abs/1803.10122"
  },
  "1811.04551": {
    "fullTitle": "Learning Latent Dynamics for Planning from Pixels",
    "authors": "Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha, Honglak Lee, James Davidson",
    "venue": "ICML 2019",
    "source": "https://proceedings.mlr.press/v97/hafner19a.html"
  },
  "1912.01603": {
    "fullTitle": "Dream to Control: Learning Behaviors by Latent Imagination",
    "authors": "Danijar Hafner, Timothy Lillicrap, Jimmy Ba, Mohammad Norouzi",
    "venue": "ICLR 2020",
    "source": "https://openreview.net/forum?id=S1lOTC4tDS"
  },
  "2210.07729": {
    "fullTitle": "Model-Based Imitation Learning for Urban Driving",
    "authors": "Anthony Hu, Gianluca Corrado, Nicolas Griffiths, Zak Murez, Corina Gurau, Hudson Yeo, Alex Kendall, Roberto Cipolla, Jamie Shotton",
    "venue": "NeurIPS 2022",
    "source": "https://arxiv.org/abs/2210.07729"
  },
  "2311.16038": {
    "fullTitle": "OccWorld: Learning a 3D Occupancy World Model for Autonomous Driving",
    "authors": "Wenzhao Zheng, Weiliang Chen, Yuanhui Huang, Borui Zhang, Yueqi Duan, Jiwen Lu",
    "venue": "ECCV 2024",
    "source": "https://github.com/wzzheng/OccWorld"
  },
  "2408.14197": {
    "fullTitle": "Driving in the Occupancy World: Vision-Centric 4D Occupancy Forecasting and Planning via World Models for Autonomous Driving",
    "authors": "Yu Yang, Jianbiao Mei, Yukai Ma, Siliang Du, Wenqing Chen, Yijie Qian, Yuxiang Feng, Yong Liu",
    "venue": "AAAI 2025",
    "source": "https://arxiv.org/abs/2408.14197"
  },
  "2409.16663": {
    "fullTitle": "Mitigating Covariate Shift in Imitation Learning for Autonomous Vehicles Using Latent Space Generative World Models",
    "authors": "Alexander Popov, Alperen Degirmenci, David Wehr, Shashank Hegde, Ryan Oldja, Alexey Kamenev, Bertrand Douillard, David Nistér, Urs Muller, Ruchi Bhargava, Stan Birchfield, Nikolai Smolyanskiy",
    "venue": "ICRA 2025 Workshop · Robots in the Wild",
    "source": "https://arxiv.org/abs/2409.16663"
  },
  "2605.28544": {
    "fullTitle": "DriveWAM: Video Generative Priors Enable Scalable World-Action Modeling for Autonomous Driving",
    "authors": "Chen Shi, Jinrui Xu, Shaoshuai Shi, Kehua Sheng, Bo Zhang, Li Jiang",
    "venue": "NeurIPS 2026",
    "source": "https://github.com/chenshi3/DriveWAM"
  },
  "2608.07468": {
    "fullTitle": "SimWAM: A Simple World Action Model for End-to-End Autonomous Driving",
    "authors": "Zongchuang Zhao, Xin Zhou, Tianyang Xu, Zhengyang Sun, Kaixuan Zhou, Yu Wu, Honglin Li, Dingkang Liang, Xiang Bai",
    "venue": "arXiv 2026 (게재지 미확인)",
    "source": "https://github.com/H-EmbodVis/SimWAM/"
  },
  "2611.24192": {
    "fullTitle": "TrajWAM: Trajectory-Conditioned Future Learning for Vision-Language Driving",
    "authors": "Xuerui Fang, Gulimila Kezierbieke, Chen Wangxing, Hui Li",
    "venue": "arXiv 2026 (게재지 미확인)",
    "source": "https://github.com/FangWD520/TrajWAM"
  },
  "2612.05381": {
    "fullTitle": "CLoSe-WAM: Closed-Loop Self-Correction for World-Action Driving Models",
    "authors": "Fengcheng Yu, Dhruv Parikh, Thang Vu, Maulik Bhatt, Yu Zeng, Junjie Ye, Igor Vasiljevic, Rowan Thomas McAllister, Charles C Ochoa, Yue Wang, Vitor Campagnolo Guizilini",
    "venue": "arXiv 2026 (게재지 미확인)",
    "source": "https://ffengc.github.io/CLoSe-WAM/"
  }
};
papers.forEach(p => Object.assign(p, bibliography[p.arxiv]));
