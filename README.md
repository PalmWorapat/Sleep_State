นี่คือคำอธิบายรายละเอียดของโจทย์และการทำงานของ Pipeline Code สำหรับโปรเจกต์ **Sleep Stage Classification** โดยจัดรูปแบบเป็น Markdown เพื่อให้นำไปคัดลอกและใช้งานต่อได้ง่ายครับ

# 💤 อธิบายโจทย์: Sleep Stage Classification

**เป้าหมายหลัก (Task):**
โจทย์นี้เป็นการจำแนกช่วงการนอนหลับ (Sleep Stage Classification) จากข้อมูลสัญญาณเซ็นเซอร์ทางสรีรวิทยา (Signal Processing) 

**ตัวแปรคุณลักษณะ (Features):** ข้อมูลถูกเก็บจากเซ็นเซอร์ต่างๆ ดังนี้
* `BVP`: ปริมาตรเลือดที่ไหลเวียนผ่านหลอดเลือดฝอย (Blood volume pulse)
* `IBI (ms)`: ระยะเวลาที่เว้นว่างระหว่างการเต้นของหัวใจ (Inter-beat interval)
* `EDA (µS)`: กิจกรรมทางไฟฟ้าของผิวหนัง (Electrodermal activity)
* `TEMP (°C)`: อุณหภูมิของผิวหนัง (Skin temperature)
* `ACC_X`, `ACC_Y`, `ACC_Z`: ความเร่งแบบสามแกน (Triaxial accelerometry)
* `HR (bpm)`: อัตราการเต้นของหัวใจ (Heart rate)

**คลาสเป้าหมาย (Labels):**
แบ่งออกเป็น 5 คลาส ได้แก่ **N1, N2, N3, R, W** (ตื่นและระยะการนอนหลับต่างๆ) โดยฉลากเหล่านี้ถูกบันทึกทุกๆ 30 วินาที

**รายละเอียดชุดข้อมูล (Dataset Details):**
* **Sampling rate:** 16Hz (เก็บข้อมูล 16 จุดใน 1 วินาที)
* **Segmentation:** การทำนายจะทำในลักษณะช่วงเวลา (Segment) ละ 30 วินาที
* **ขนาดข้อมูล:** ข้อมูลสำหรับฝึกสอน (Train set) มาจากกลุ่มตัวอย่าง 83 คน และข้อมูลสำหรับทดสอบ (Test set) มาจากกลุ่มตัวอย่าง 10 คน

**เกณฑ์การประเมินผล (Evaluation Metric):**
* ประเมินผลด้วยค่า **F1-Score (weighted)**
* แบ่งการคิดคะแนนเป็น Public Leaderboard 50% และ Private Leaderboard 50%

---

# 💻 อธิบาย Pipeline Code

Pipeline ในไฟล์ `sleep_best.ipynb` ถูกออกแบบมาเพื่อจัดการกับข้อมูล Time-series ทรงพลังด้วยเทคนิค Feature Engineering และการทำ Ensemble ของโมเดลแบบ Tabular มีขั้นตอนดังนี้:

### 1. การตั้งค่าและการจัดการข้อมูลเบื้องต้น (Setup & Data Loading)
* มีการกำหนดค่าความยาวของ Segment เท่ากับ 480 จุด (มาจาก 16Hz × 30 วินาที)
* โหลดข้อมูลจากไฟล์ CSV และจัดการกับค่าว่าง (Missing Values) ด้วยการเติมข้อมูลไปข้างหน้าและย้อนหลัง (`ffill` และ `bfill`) รวมถึงสร้าง Mask เพื่อจดจำสัดส่วนของข้อมูลที่หายไป (`missing_ratio`)

### 2. การสกัดคุณลักษณะทางสัญญาณ (Feature Extraction)
เนื่องจากโมเดลตระกูล Tree-based/Tabular ไม่สามารถรับข้อมูลดิบแบบ Time-series ได้โดยตรง จึงต้องมีการสกัด Features จากสัญญาณความยาว 480 จุดในแต่ละ Segment ให้กลายเป็นค่าสถิติ โดยแบ่งเป็น:
* **Signal Stats:** ค่าเฉลี่ย, ส่วนเบี่ยงเบนมาตรฐาน, ค่าต่ำสุด-สูงสุด, มัธยฐาน, เปอร์เซ็นไทล์ต่างๆ (q10, q25, q75, q90), ความเบ้ (Skew), ความโด่ง (Kurtosis), พลังงาน (Energy) และอัตราการตัดผ่านศูนย์ (Zero-crossing rate)
* **Chunk & Difference Stats:** แบ่งสัญญาณย่อยออกเป็น 4 ส่วนเพื่อหาค่าเฉลี่ยและหาค่าความชัน (Slope)
* **Spectral Features:** แปลงสัญญาณไปสู่โดเมนความถี่ (Frequency Domain) เพื่อหาค่า Bandpower (ย่านความถี่ต่ำ กลาง สูง), ความถี่หลัก (Dominant freq), และ Spectral Entropy
* **Sensor Correlations:** คำนวณความสัมพันธ์ระหว่างเซ็นเซอร์ต่างๆ เช่น BVP กับ HR หรือ EDA กับ TEMP

### 3. การคัดเลือกคุณลักษณะ (Feature Selection)
* ใช้ `VarianceThreshold` เพื่อตัด Features ที่เป็นค่าคงที่ออกไป (ช่วยลดจำนวน Features ที่ไม่จำเป็นและเพิ่มความเร็วในการเทรน)

### 4. การแบ่งข้อมูลและเทรนโมเดล (Cross Validation & Model Zoo)
* **Validation Strategy:** ใช้การแบ่ง K-Fold แบบตระหนักถึงกลุ่มตัวอย่าง (`GroupKFold` หรือ `StratifiedGroupKFold`) โดยอิงตาม `subject_id` เพื่อป้องกันไม่ให้ข้อมูลของคนๆ เดียวกันไปโผล่ทั้งใน Train และ Validation ซึ่งจะทำให้เกิด Data Leakage
* **Model Zoo:** เตรียมโมเดลไว้ 4 ตัว ได้แก่ Logistic Regression, Random Forest, Extra Trees และ HistGradientBoosting

### 5. การทำ Ensemble และ Temporal Smoothing (หัวใจสำคัญ)
* **Ensemble:** นำผลความน่าจะเป็น (Probability) ของโมเดลตัวท็อปๆ (เช่น hgb, rf, et) มารวมกันด้วยการถ่วงน้ำหนัก (Weighted Average) ตามประสิทธิภาพจากคะแนน F1
* **Temporal Smoothing:** เนื่องจากวงจรการนอนหลับของมนุษย์มีความต่อเนื่องกัน โค้ดจึงมีการใช้ "หน้าต่างปรับเรียบ" (Smoothing window) เพื่อนำค่าความน่าจะเป็นของ Segments ที่อยู่ติดกัน (ก่อนและหลัง) มาปรับค่าร่วมกัน ซึ่งในที่นี้พบว่าการใช้ `window=5` ให้ผลลัพธ์ที่ดีที่สุด

### 6. การสร้างไฟล์ส่งคำตอบ (Submission)
* โมเดลจะทำนายผลข้อมูล Test Set ด้วยโมเดลและน้ำหนักแบบ Ensemble รวมถึงผ่านการทำ Smoothing
* ส่งออกไฟล์ลัพธ์หลายรูปแบบ เช่น `submission_raw.csv` (ยังไม่ Smooth) และ `submission.csv` (Smooth แล้ว พร้อมส่งเข้าระบบการแข่งขัน)
