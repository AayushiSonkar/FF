# Presentation

## 2-minute script

“Good morning. Mera project FairStrike hai, carrom ke kuch visual fouls ko camera se observe karne ka prototype. Manual umpiring mein kuch events par disagreement ho sakta hai. Is project ka goal complete official umpire banana nahi, balki board aur pieces se measurable visual facts nikal kar selected rules consistently apply karna hai.

Input webcam/phone-as-webcam ya uploaded image hai. Pehle board corners detect ya manually mark hote hain. Homography tilted board ko 600 by 600 top-down view banati hai. OpenCV Hough circle candidates, radius, edges aur colour cues se striker aur coins detect karta hai. Centroid tracker IDs maintain karta hai; shot state machine movement start aur settling identify karti hai. Phir separate RuleEngine chaar prototype rules evaluate karta hai. Result UI par aata hai, foul par annotated evidence JPG aur game history JSON mein save hoti hai. Firestore optional hai.

Analogy se, camera replay deta hai, calibration field ko seedha map karti hai, tracker pieces ko IDs deta hai, aur written rules wala third umpire facts par call karta hai. Testing digital/simulated board aur automated synthetic/fake-camera tests par hui. Physical board accuracy measure nahi hui; isliye koi accuracy percentage claim nahi karti.

Current limitations lighting, glare, occlusion, coin ID swaps aur sirf chaar implemented rules hain. Future mein labelled physical-board evaluation, stronger tracking/FPS-aware motion logic aur expert-reviewed rule coverage par kaam karungi. Yeh explainable B.Tech prototype hai, production umpire replacement nahi. Thank you.”

## 5-minute outline

| Samay | Kya dikhana/bolna |
|---|---|
| 0:00-0:45 | Title, carrom foul judgement problem, scope: selected prototype rules. |
| 0:45-1:40 | Pipeline diagram: frame -> corners -> warp -> detect -> track -> shot -> rules -> evidence/history. “CV facts, rules decide.” |
| 1:40-2:30 | Homography, Hough/HSV, centroid tracker, state machine; Python/OpenCV/Streamlit rationale and trade-offs. |
| 2:30-3:40 | Safe app demo: Start Game -> upload known digital frame -> calibration preview -> detections/result/history. Camera optional; avoid promising automatic foul every time. |
| 3:40-4:20 | R001-R004 names, one limitation each; clarify rules are prototype interpretations. |
| 4:20-5:00 | Tests and honest scope: digital/synthetic/fake camera, no physical accuracy number; future work; invite questions. |

## Diagram to draw

```text
Image/camera -> 600x600 board -> circles -> IDs/motion -> shot facts
                                                     -> R001-R004
                                                     -> verdict/evidence/JSON
```
