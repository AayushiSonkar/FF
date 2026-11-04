# Technology justification

| Technology / method | Kyun, alternative aur trade-off |
|---|---|
| Python | OpenCV, Streamlit aur readable modular code. C++ faster ho sakta, par demo/iteration harder. |
| OpenCV classical CV | Camera, warp, edges, contours, Hough, colour; CPU-friendly and inspectable. YOLO alternative ko labelled data/training/resources chahiye; classical CV lighting/occlusion mein brittle hai. |
| HSV masks + contours + geometry | Board candidate ko colour and shape se rank karte hain. Learned board segmentation alternative; thresholds board colour par depend. |
| Homography (`getPerspectiveTransform`) | 4 corners se perspective normalize karke geometry common 600x600 coordinates mein. Full camera calibration chessboard-based alternative; extra setup. Four corners galat hon to output bhi galat. |
| HoughCircles | Coins/striker approximately round; radius constraints proposals deti hain. Contours/minEnclosingCircle or YOLO alternatives; overlap/glare par Hough false/missed circles. |
| HSV/local colour stats | Coin/queen classification ke simple interpretable cues. Trained classifier alternative; lighting and theme variation hurts colour thresholds. |
| Centroid nearest-neighbour tracker | Lightweight IDs and velocity; DeepSORT/Kalman+Hungarian alternative more robust but more complexity. Crossing/overlapping coins can swap IDs. |
| Shot finite state machine | Explicit READY -> striker -> objects -> settled/timeout phases; easy to explain/test. Optical flow/learned event classifier alternative; thresholds depend on FPS and noise. |
| Separate RuleEngine | CV supplies facts, rules decide; rules independently test/changeable. One UI if-else alternative simpler initially but tightly coupled. Current rules only prototype subset. |
| Streamlit | Python-native fast review UI. Flask/JS or PyQt alternative gives control, costs more implementation; Streamlit reruns script, so session state/lifecycle matter. |
| Worker process + OpenCV camera | Isolates some camera-driver stalls and communicates frames through files. In-process alternative simpler; process/JPEG has coordination and latency cost. |
| JSON local storage | Human-readable and no DB setup; SQLite alternative better concurrent querying/transactions. JSON is not ideal for many simultaneous writers. |
| Firebase Admin / Firestore | Optional cloud game/shot/foul history integration. SQLite/local-only alternative; requires project/credentials/network and live configuration not verified here. Images remain local. |
| dotenv | Config/secrets paths stay out of source; hardcoded credentials unsafe. `.env` still must be kept private/untracked. |
| NumPy | Fast image arrays and coordinate math, paired naturally with OpenCV. Python nested lists alternative slower/less convenient. |
| pytest + fixtures | Deterministic logic/regression checks without physical camera/Firebase. Manual-only alternative weaker repeatability; tests don't establish real-world accuracy. |

## Panel ke short answers

- **Deep learning kyun nahi?** “Labelled physical-board dataset aur GPU budget available nahi tha. Explainable CPU-friendly classical CV choose ki; robust dataset-based detector future experiment hai.”
- **HoughCircles kyun?** “Objects circular hain aur board warp ke baad expected radius range known hai. Candidate ko edge, radius, position aur colour filters se verify karte hain.”
- **Homography kyun?** “Tilted camera view ko square 600x600 board coordinates mein laati hai. Isse pockets, baseline aur object-size thresholds consistent rehte hain.”
- **Centroid tracker kyun?** “Prototype mein low-compute continuity aur velocity chahiye thi. Simple nearest-neighbour explainable hai; crossing coins par ID swap known trade-off hai.”
- **Streamlit kyun?** “Python code se reviewable UI jaldi bani. Production-grade frontend control kam hai, aur reruns ke liye session state/camera release carefully handle kiya.”
- **Firebase kyun?** “Cloud history integration project ka component hai, par local JSON offline demo ko available rakhta hai. Live upload is workspace mein test nahi hua.”
