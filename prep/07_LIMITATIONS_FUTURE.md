# Limitations and future work

## Current limitations

- Physical carrom board par evaluation nahi; digital/simulated board, synthetic images/fake camera tests use hue. Accuracy/precision/recall percentage available nahi.
- Hough/HSV/geometry thresholds lighting, glare, shadow, moire, camera angle, board design aur occlusion se badal sakte hain.
- Auto board detection wood-like colour assumption rakhta hai; manual corners fallback hain. Wrong corners downstream geometry ko distort karte hain.
- Centroid tracking crossing/overlapping coins par ID swap kar sakta hai; shot detector ke pixel-per-frame thresholds FPS dependent hain.
- Sirf R001-R004 visual prototype rules; coin touch, due, queen cover jaise official cases nahi. Kuch occlusion ko foul samajhne ka risk hai.
- “Real-time” ka matlab live frames process karne ka path hai, FPS/latency guarantee nahi. Virtual camera support OS/driver dependent.
- Firebase integration code hai, lekin is workspace mein live project/upload verify nahi hua; local JSON path available hai.

## 5 realistic improvements

1. Physical board ke labelled videos/images collect karke lighting, angles, piece types aur fouls par split evaluation set banayein; precision/recall, false foul rate report karein.
2. Calibration/detection thresholds ko UI/configurable profile mein rakhein; board type/resolution ke liye repeatable tuning aur confidence calibration add karein.
3. Tracker mein motion prediction + global assignment (e.g. Kalman + Hungarian) aur occlusion recovery evaluate karein; simple baseline ke against compare karein.
4. FPS-normalized motion/settling logic and camera timestamps add karein; jitter/slow-motion cases par replay tests banayein.
5. Visually observable official rules ko one-by-one implement karein, domain expert review + evidence audit ke baad; alternatively labelled data justify kare to detector compare karein. Rule engine separate rakhein.

## “Kya challenges aaye?” jawab

“Sabse bada challenge camera ka `opened` hona aur actual frame milna alag cheez hai—especially virtual camera/Windows backend ke saath. Doosra challenge tilted board ko normalize karna tha, isliye manual-corner fallback rakha. Detection ko explainable aur CPU-friendly rakhne ke liye Hough/colour thresholds tune kiye, par lighting aur overlap ki limitations clearly rakhi. Physical board available nahi tha, isliye real-world accuracy claim karne ke bajay digital/synthetic tests aur honest scope diya.”
