# 🏭 AI FACTORY INTELLIGENCE HUB

### Hackathon Project Report

**Name:** Kashaf Ali
**Roll Number:** 804773
**Course:** AI & Data Science
**Project:** AI Factory 2.0

---

## 1. Project Overview

AI Factory Intelligence Hub ek AI-based manufacturing system hai jo factory machines ki health monitor karta hai aur potential machine failure ka risk predict karta hai.

System **Temperature, Vibration, Pressure aur Machine Age** ko analyze karke machine failure probability calculate karta hai.

---

## 2. Dataset & Machine Learning

Project mein Python, NumPy aur Pandas se **1,000 records ka synthetic factory dataset** create kiya gaya.

Machine failure ko temperature, vibration, pressure aur machine age ki conditions ke basis par label kiya gaya.

**Random Forest Classifier** use kiya gaya aur dataset ko **80% training aur 20% testing** mein divide kiya gaya.

Model ki evaluation ke liye **Accuracy aur Classification Report** use ki gayi.

Trained model:

`factory_failure_model.pkl`

mein save kiya gaya.

---

## 3. Predictive Maintenance

Predictive Maintenance Agent trained Random Forest model se failure probability calculate karta hai.

Machine ko teen conditions mein classify kiya jata hai:

* 🟢 Stable
* 🟡 Warning
* 🔴 Critical

---

## 4. Computer Vision Agent

Computer Vision Agent **OpenCV** ka use karta hai.

Image se:

* Brightness
* Edges
* Edge Ratio
* Texture Variation

calculate karke visual anomaly score generate kiya jata hai.

Result ko Low, Medium ya High severity mein classify kiya jata hai.

---

## 5. Multi-Agent System

Project mein three specialized agents hain:

**Vision Agent:** Product image analysis.

**Predictive Maintenance Agent:** Machine failure prediction.

**Knowledge/SOP Agent:** Machine condition ke according maintenance procedure recommend karta hai.

---

## 6. Explainable AI

Random Forest ki **Feature Importance** use karke dashboard mein important factory features visualize kiye jate hain.

Isse user ko samajhne mein help milti hai ke prediction mein kaun se features important hain.

---

## 7. Digital Twin

Digital Twin What-If simulation ke through user temperature, vibration aur pressure change karke predicted failure risk compare kar sakta hai.

---

## 8. Human-in-the-Loop

AI recommendation ke baad final decision human supervisor karta hai.

Supervisor:

* Approve
* Reject
* Further Inspection

mein se decision select kar sakta hai.

---

## 9. Web Application

Complete system **Streamlit** web application mein develop kiya gaya hai.

Application mein telemetry, prediction, multi-agent analysis, feature importance, Digital Twin simulation aur supervisor decision controls available hain.

---

## 10. Conclusion

AI Factory Intelligence Hub factory machine monitoring aur predictive maintenance ke liye ek integrated AI prototype hai.

Project mein **Machine Learning, Computer Vision, Multi-Agent AI, Explainable AI, Digital Twin aur Human-in-the-Loop** ko ek single application mein combine kiya gaya hai.

### Project Principle

**AI Predicts → AI Explains → Simulation Compares → Human Decides**

---

### Student

**Kashaf Ali | Roll No. 804773 | AI & Data Science**