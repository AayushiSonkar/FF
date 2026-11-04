# FairStrike Viva Q&A (40 questions)

Har answer **2–4 lines**. Overclaim mat karna. Agar nahi pata: limitation bolo, guess accuracy % mat do.

---

## A. Basic / project

**1. Project kya hai?**  
FairStrike ek prototype hai jo camera frame se carrom board, striker aur coins detect karke chhote visual fouls (VALID/FOUL) decide karta hai. Yeh production umpire nahi hai. Testing digital/simulated board par hui, physical board accuracy measure nahi hui.

**2. Problem statement?**  
Fouls insaan judge karta hai, dispute ho sakta hai. Hum dekhte hain ki classical CV se board+objects follow karke documented prototype rules lagayi ja sakti hain ya nahi.

**3. Objective?**  
Webcam/phone-webcam se frame lo, board calibrate karo, striker/coins track karo, shot detect karo, 4 rules se result do, evidence save karo, local history (optional Firestore).

**4. AI / model konsa hai?**  
Deep learning model nahi. Classical OpenCV: Canny, contours, HoughCircles, HSV, homography. “AI-powered” ka matlab yahan vision pipeline + decision rules hai, neural net nahi.

**5. Input kya hai, output kya?**  
Input: camera frame ya uploaded image. Output: annotated board view, shot facts, VALID/FOUL, foul par evidence JPG, `game.json`, optionally Firestore documents.

**6. Tech stack kyun yeh?**  
Python+OpenCV CPU par chal jata hai aur explainable hai. Streamlit se jaldi demo UI. Firebase project component hai lekin bina credentials ke local JSON kaam karta hai. Pytest se camera ke bina regression.

**7. Dataset kahan se?**  
Kaggle-style labelled foul dataset nahi. Tests synthetic OpenCV-drawn boards use karte hain, plus ek real digital-board frame `tests/data/real_board_frame_game014.png`. Radius/colour values us digital board ke 600×600 view par tune hue.

**8. Real-time ka matlab?**  
Live Detection camera frames sequentially process karti hai. Hard FPS guarantee nahi. Slow laptop par frame slider kam rakho. “Real-time” prototype demo hai, broadcast-grade latency nahi.

**9. Phone camera kaise?**  
FairStrike DroidCam connection nahi banata. Phone app pehle Windows webcam expose kare, Windows Camera se check karke **band** karo, phir FairStrike index select kare. Network URL bhi ho sakta hai.

**10. Module structure kyun aisi?**  
Ek module ek kaam: camera, board, objects, tracking, shot, rules, evidence, firebase, thin UI. `pipeline.py` glue hai taaki Streamlit ke bina tests chal saken. Principle: CV facts, rule engine decision.

---

## B. Code-level

**11. Entry point kaunsi file?**  
`python -m streamlit run src/app/streamlit_app.py` → `main()`. `st.set_page_config`, `init_state`, sidebar, selected page function. Import pe camera/Firebase nahi khulte.

**12. Streamlit rerun kya problem hai?**  
Har click par script dubara chalti hai. Isliye game, calibration, pipeline `session_state` mein. Camera handle reruns ke beech nahi rakhte; try/finally se release.

**13. `pipeline.process_frame` kya karta hai?**  
Frame ko `calibration.warp` se 600×600 board view, phir `process_board_view`: striker, coins, tracker.update, shot_detector.update. Shot complete ho to RuleEngine + `_record_shot`.

**14. Homography / calibration?**  
4 ordered corners + square destination se `cv2.getPerspectiveTransform`. `warpPerspective` top-down view. Galat corners = tedha board = galat pockets/baseline = galat fouls.

**15. Board auto-detect kaise?**  
Chhoti working image, wood HSV mask + Canny contours, quad score (shape + wood fraction ≥ 50%), optional Hough outer-edge refine. Score < 0.65 → manual corners. Confidence accuracy % nahi.

**16. HoughCircles?**  
Blurred gray par circle proposals (centre, radius). Phir edge_support, size, pocket distance, colour filters. False circles board markings se aa sakte hain; isliye filters.

**17. Striker vs coin kaise alag?**  
Pehle **radius band** (striker ~19–28 px, coin ~12–20 on 600 view). Queen ko high red_fraction se alag. Size digital board change ho to `StrikerParams`/`CoinParams` retune.

**18. Tracker ka algorithm?**  
Centroid nearest-neighbour, same group only, `max_distance=45`. Greedy shortest pairs. Missed > 30 frames → track delete. Smoothed velocity. Coins cross to ID swap ho sakta.

**19. Shot kab start/end?**  
READY mein striker speed > 3 px/frame → STRIKER_MOVING. Coin move ya striker disappear → OBJECTS_MOVING. 6 frames speed < 1 → complete. 300 frames → timeout. Sirf striker hath se sarak ke ruke to cancel (not a shot).

**20. RuleEngine kaise decide karta hai?**  
`ShotInfo` facts. Har rule PASS/FOUL/NOT_EVALUATED. Koi FOUL → overall FOUL else VALID. `disabled_rule_ids` se rule band. Official federation rules claim nahi.

**21. R001 striker pocketed?**  
End par striker invisible **aur** last position pocket centre ke 2.5×pocket_radius ke andar. Door missing = NOT_EVALUATED, kyunki occlusion ho sakti. Hath pocket ke paas bhi false foul de sakta.

**22. Firebase kaise, key kahan?**  
`.env` mein `FIREBASE_PROJECT_ID` + credentials **path**. Key file repo mein nahi. Connect button par `firebase_admin`. Fail → local mode. Tests fake client. Live upload yahan verify nahi.

**23. WorkerCamera kyun?**  
Camera alag process, frames `latest.jpg` se. Driver hang Streamlit ko freeze kam kare. Heartbeat `alive` file. Tests `FAIRSTRIKE_CAMERA_MODE=inprocess` + fake capture.

**24. Evidence kab save?**  
Sirf foul par `save_evidence`. Board copy + circles + banner “Shot N: FOUL” + rule ids. Unique filename, overwrite nahi. Firestore mein image nahi, relative path.

**25. `opened` vs `frame received`?**  
`VideoCapture.isOpened()` handle. Virtual cameras open karke blank/placeholder de sakti. Scan tabhi success jab numpy frame size > 0. Settle 2s latest frame (DroidCam splash skip).

---

## C. “Yeh line / module hata den to?”

**26. `warpPerspective` hata den to?**  
Objects camera pixels mein rahenge. Pocket/baseline ratios 600-square par defined hain, tilt par galat. Detection ranges tootengi. Calibration isliye pehla serious step hai.

**27. Wood fraction check hata den to?**  
Koi bhi bada rectangle (table, UI panel, red background) board ban sakta. `MIN_WOOD_FRACTION=0.50` false positive rokta. Digital cream board par depend karta; physical dark table par retune.

**28. `edge_support` filter hata den to?**  
Hough random dark blobs ko circle maan lega. Perimeter par Canny hits circle-likeness. Bahut strict → real coins miss (blur). Threshold tradeoff hai, magic nahi.

**29. Tracker IDs hata ke sirf current detections?**  
Shot detector ko pata nahi chalega same striker move ho raha ya naya blob. `moved_coin_ids` / `lost_coin_ids` tootenge. Rules jo last position use karti hain, track history ke bina weak.

**30. R002 unknown start ko PASS kar den to?**  
Aaj missing start = FOUL (strict). PASS karoge to unplaced/undetected striker VALID ho sakta — under-call. Panel ko bolo: prototype policy, official nahi; evidence review chahiye.

**31. `os.environ.setdefault(...HW_TRANSFORMS, "0")` cv2 ke baad shift kar den to?**  
Kaam nahi karega: OpenCV import pe MSMF init. DroidCam/MSMF blank frames wapas aa sakte. Isliye `streamlit_app` pehle `phone_camera` import karta hai.

**32. Camera `finally: release()` hata den to?**  
Windows mein camera lock. Doosri app/FairStrike page fail “busy”. Streamlit rerun leak. Lifecycle tests isi release ke liye hain.

---

## D. “Dataset / environment badal den to?”

**33. Physical board use karein to kya change?**  
Lighting, wood HSV, coin colours, pocket inset, striker/coin radius px, maybe camera angle. Auto-detect fail → manual corners. Accuracy tabhi bolo jab labelled frames par precision/recall nikaalo.

**34. Camera resolution/FPS badal den to?**  
Warp ke baad objects 600-view par rehte, lekin Hough blur/param2 change ho sakta. Shot thresholds **px/frame**: 30 FPS vs 10 FPS par same 3.0 alag physical speed. Retune `ShotParams`.

**35. Digital board theme (blue instead of wood) to?**  
`_wood_mask` HSV fail → auto-detect fail. Manual corners kaam karenge. Coin `classify_coin` ring-relative hai, thoda robust, lekin queen red_fraction lighting par toot sakti.

**36. Zyada coins / overlapping pile?**  
Hough overlap miss. Tracker IDs swap. Lost coins pocket vs pile confuse. Prototype isolated discs assume karta. Pile handling future scope.

---

## E. Limitations, testing, future

**37. Limitations (short list)?**  
No physical-board accuracy number. Lighting/glare/moire/occlusion. 4 rules only. Tracker swaps. Motion thresholds not physics. DroidCam not guaranteed. Firestore live unverified. Confidence ≠ accuracy.

**38. Tests kya prove karte hain, kya nahi?**  
Prove: module logic on synthetic frames, fake cameras, one digital-board PNG regression, UI smoke. **Nahi:** real DroidCam is laptop, real Firebase, official rule completeness, % accuracy. `pytest.ini` backup folder skip karta.

**39. Future scope (realistic 3)?**  
(1) Physical labelled evaluation set. (2) More rules that visual facts support. (3) Better tracker / optional YOLO **same** RuleEngine ke saath. Native Windows capture agar OpenCV virtual cam fail.

**40. Agar panel bole “yeh ready product hai?”**  
Nahi. Yeh B.Tech prototype + test suite + honest limitations hai. Umpire replacement claim galat hoga. Contribution: explainable pipeline, evidence, local+cloud history design, camera honesty (`opened` vs frame).
