# Viva Q&A (40 short model answers)

Answers ko apni voice mein bolo. Physical accuracy ya “trained AI” claim mat karo.

## Basic

1. **Project kya karta hai?** FairStrike camera/image se carrom board aur pieces detect karke shot follow karta hai. Chaar visual prototype rules se VALID/FOUL aur evidence/history deta hai; production umpire nahi.
2. **Problem kya hai?** Kuch fouls ko aankh se judge karne par disagreement ho sakta hai. Project visual facts ko consistent, inspectable rule checks se jodne ka prototype hai.
3. **Objective?** Board normalize karna, striker/coins detect-track karna, shot boundaries identify karna, selected rules apply karna aur result save karna.
4. **Kya AI/model use hua?** Neural network train nahi hua. Classical computer vision (OpenCV) aur explicit rules hain; “AI-powered” ko deep-learning claim na samjhein.
5. **Input/output?** Input webcam/phone webcam ya uploaded frame; output board view, detections, shot verdict, foul evidence image aur local game JSON; cloud optional.
6. **Dataset?** Labelled physical dataset nahi hai. Synthetic fixtures, fake camera tests aur ek digital-board image regression use hui; isliye real-world accuracy number nahi.
7. **Tech stack kyun?** Python/OpenCV CV ke liye, Streamlit quick UI, NumPy image math; JSON local persistence. Firebase optional integration hai.
8. **Architecture principle?** CV facts produce karti hai, RuleEngine decision deta hai. UI orchestration hai, logic modules alag hain.
9. **Entry point?** `python -m streamlit run src/app/streamlit_app.py`; app `main()` navigation/state initialize karti hai.
10. **Real-time guaranteed hai?** Nahi. Live loop hai, par FPS/latency hardware, camera aur image processing par depend hai.

## Code-level

11. **Calibration kaise?** Four ordered corners ko square 600x600 destination se map karke homography nikalti hai; `warpPerspective` top-down view banata hai.
12. **Board auto-detection?** Wood HSV mask, edges/contours, quad geometry aur wood fraction se candidate rank hota hai. Confidence heuristic hai, accuracy % nahi.
13. **HoughCircles?** Gradient-based circle candidates deta hai (center/radius). Filters baad mein candidate verify karte hain; Hough akela final detector nahi.
14. **Striker vs coin?** Mostly expected radius bands and additional edge/colour/position filters. Board scale/theme badle to thresholds retune honge.
15. **Tracker algorithm?** Same object group ke centroids ko max distance ke andar greedy nearest matching. Lightweight hai, crossing coins par ID swap possible.
16. **Shot kab start?** READY state mein striker speed movement threshold se upar jaye to start position record karke STRIKER_MOVING hota hai.
17. **Shot kab end?** Coin movement ya striker loss objects phase start karte hain; objects specified consecutive frames slow rahein to settled; max frames par timeout.
18. **Placement-only movement?** Striker hile par coins na hile aur striker ruk jaye to cycle cancel hoti hai, kyunki ise shot nahi maana gaya.
19. **Rule outcomes?** Har rule PASS, FOUL ya NOT_EVALUATED reason deta hai. Koi FOUL ho to aggregate verdict FOUL; warna VALID.
20. **R001?** End par striker absent aur last location pocket ke paas ho to pocket foul. Door absent hona alone enough nahi, kyunki occlusion mumkin hai.
21. **R002?** Striker start baseline zone ke bahar ya unknown ho to prototype FOUL. Baseline approximation hai, official umpire interpretation claim nahi.
22. **R003?** Shot settling timeout ho to illegal-shot-state foul. Motion noise bhi timeout kar sakta, isliye limitation hai.
23. **R004?** Striker board edge ke paas vanish ho aur pocket ke paas na ho to out-of-bounds. Edge occlusion false signal de sakti hai.
24. **Evidence kaise banti hai?** Foul par current board copy par detections/rule banner annotate karke unique JPG save hoti hai. Existing evidence overwrite nahi hoti.
25. **Firebase?** `FirestoreManager` configured credentials par connect/upload karta hai; game, shots, fouls documents. Is workspace mein live upload verify nahi, local JSON fallback hai.

## “Yeh line hata den to?”

26. **`warpPerspective` hatao?** Tilted camera geometry normalize nahi hogi. Pocket distances, radius bands aur baseline checks inconsistent/galat ho sakte hain.
27. **Edge-support filter hatao?** Hough ke weak/random circles zyada accept ho sakte hain. Threshold bahut strict ho to real blurred coins miss honge.
28. **Tracker hatao?** Frames ke objects ki identity/velocity continuity nahi rahegi. Shot start/end aur moved/lost coin facts kam reliable honge.
29. **Camera `finally: release()` hatao?** Exception ke baad device handle busy reh sakta hai; Windows rerun ya doosri app camera open na kar paye.
30. **Unknown start ko R002 mein PASS karo?** Missing/undetected striker placement bina penalty VALID ho sakta hai. Current FOUL conservative prototype policy hai, official rule nahi.
31. **Wood-fraction check hatao?** Koi large rectangular non-board region candidate ban sakta hai. Check false positives ghataata hai, par colour assumptions phir bhi rehti hain.
32. **HSV queen check hatao?** Red queen striker/coin candidates se confuse ho sakti. Colour cue lighting ke saath unreliable bhi ho sakta hai.

## Dataset/environment badle to

33. **Physical board par?** Lighting, colour, camera angle, radii/pocket geometry re-evaluate karni hogi. Labelled physical set ke bina accuracy claim nahi karungi.
34. **Blue/other theme?** Wood mask auto-board detection fail kar sakta; manual corners kaam aa sakte. Coin/queen colour thresholds ko retune karna hoga.
35. **FPS badle?** Shot thresholds pixels/frame mein hain, isliye same physical movement ka per-frame displacement badal sakta. Time-based/FPS-normalized thresholds calibrate karne honge.
36. **Coins overlap/cross?** Hough misses aur tracker ID swaps ho sakte hain. Better assignment/prediction plus occlusion-labelled evaluation next step hai.

## Limitation/testing/future

37. **Accuracy kitni?** Validated physical-board accuracy percentage nahi hai. Tests software behavior/regression cover karte hain, field accuracy nahi.
38. **Limitations?** Lighting, occlusion, calibration, ID swaps, thresholds, limited four rules, virtual camera variability. Confidence ko accuracy nahi bolte.
39. **Kya challenges aaye?** Camera open vs frame delivery, board perspective, object thresholds aur simulation-only evaluation. Manual corners/upload fallback aur modular tests se handle kiya.
40. **Future kya?** Labelled physical evaluation; FPS-aware motion and stronger tracking; expert-reviewed additional rules. Learned detector tab compare karungi jab data justify kare.
