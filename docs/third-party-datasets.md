# Third-party datasets

Datasets from Roboflow Universe used to train footylab models. Each is licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which allows commercial use with
attribution. Keep this notice with any model trained on them. Versions and licences were checked on
2026-11-24. The three nitpreets-workspace detection versions (v1) were created on 2026-11-24 with
auto-orient only: no resizing and no augmented copies. CC BY 4.0 covers the labels as published; the match footage in
the images belongs to its broadcasters. The downloads live in `outputs/roboflow/` and are not committed.

## Ground keypoints (converted with `footylab keypoints import`)

| Dataset | Author | Version | Images | Used for |
|---|---|---|---|---|
| [sport-keypoints](https://universe.roboflow.com/nitpreets-workspace/sport-keypoints-d8fmg) | Nitpreets Workspace (extends [sportscvanalysis/sport-keypoints](https://universe.roboflow.com/sportscvanalysis/sport-keypoints)) | 4 | 235 | keypoint labels, old per-view template |
| [afl-keypoint-detection](https://universe.roboflow.com/aeyron/afl-keypoint-detection) | aeyron | 2 | 361 | keypoint labels, broadcast |

## Players, umpires and ball (downloaded for the detection milestone; not used yet)

| Dataset | Author | Version | Images | Classes |
|---|---|---|---|---|
| [afl player](https://universe.roboflow.com/nitpreets-workspace/afl-player) | Nitpreets Workspace | 1 | 3,211 | player, umpire, ball, number_region, others, screen, Water-Boy |
| [Player Detection](https://universe.roboflow.com/afl-mxijr/player-detection-1yvin) | AFL (afl-mxijr) | 3 | 992 | Player_Team_1, Player_Team_2, referee, ball, others |
| [afl tracking](https://universe.roboflow.com/afl-mmgub/afl-tracking-uusn9) | afl (afl-mmgub) | 8 | 278 | Player, Umpire, Football, ignore |
| [afl-player-object-detection](https://universe.roboflow.com/scotts-workspace-ytphz/afl-player-object-detection) | Scotts Workspace | 5 | 123 | player, umpire, ball, number_region |
| SIT764_data (nitpreets-workspace `sit764_data-kjent-r5eco`) | Nitpreets Workspace | 1 | 1,061 | player, umpire, ball, screen |
| My First Project (nitpreets-workspace `my-first-project-xeqv3-bopat`) | Nitpreets Workspace | 1 | 341 | player, umpire |
| Hawthorn-2015-Premiership (nitpreets-workspace `hawthorn-2015-premiership-sp2z7-ry3vu`) | Nitpreets Workspace | 1 | 71 | Football-players, Umpire, Ball, Water-Boy |
| [AFL Ball detection](https://universe.roboflow.com/anas-shaikh-mobilefirstapplications-com/afl-ball-detection-fzkgw) | anas-shaikh-mobilefirstapplications-com | 3 | 1,703 (3 copies of each training image) | Ball |
| [AFl Ball Tracking](https://universe.roboflow.com/kick-analyser/afl-ball-tracking-9lmhw) | Kick analyser | 1 | 967 (3 copies of each training image) | Ball |

The sportscvanalysis original (version 1, 90 images) was also downloaded. All 90 of its images are
in the nitpreets-workspace copy, so it isn't imported separately.
