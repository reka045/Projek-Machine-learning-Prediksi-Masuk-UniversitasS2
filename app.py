
import json
from pathlib import Path

import joblib
import pandas as pd

from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
app = Flask(__name__)

model = joblib.load(BASE / "model" / "model.joblib")

with open(BASE / "model" / "metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)


# Batas nilai setiap fitur
RULES = {
    "GRE Score": (260, 340),
    "TOEFL Score": (0, 120),
    "University Rating": (1, 5),
    "SOP": (1, 5),
    "LOR": (1, 5),
    "CGPA": (0, 10),
    "Research": (0, 1),
}


def category(p):
    if p >= 80:
        return "Sangat Tinggi"
    if p >= 65:
        return "Tinggi"
    if p >= 50:
        return "Sedang"
    return "Rendah"


# ==========================================
# ANALISIS PROFIL AKADEMIK
# ==========================================

def generate_analysis(row, chance):

    analysis = []
    recommendations = []

    gre = row["GRE Score"]
    toefl = row["TOEFL Score"]
    cgpa = row["CGPA"]
    university = row["University Rating"]
    sop = row["SOP"]
    lor = row["LOR"]
    research = row["Research"]

    # GRE
    if gre >= 320:
        analysis.append({
            "title": "GRE Score",
            "status": "success",
            "label": "Sangat Baik",
            "description": "Skor GRE menunjukkan kemampuan akademik "
                           "yang kuat dan dapat menjadi nilai tambah."
        })
    elif gre >= 300:
        analysis.append({
            "title": "GRE Score",
            "status": "info",
            "label": "Cukup Baik",
            "description": "Skor GRE sudah cukup baik, tetapi masih "
                           "memiliki ruang untuk ditingkatkan."
        })
        recommendations.append(
            "Tingkatkan skor GRE melalui latihan soal dan evaluasi "
            "kemampuan verbal serta quantitative."
        )
    else:
        analysis.append({
            "title": "GRE Score",
            "status": "danger",
            "label": "Perlu Peningkatan",
            "description": "Skor GRE masih perlu ditingkatkan untuk "
                           "memperkuat daya saing akademik."
        })
        recommendations.append(
            "Prioritaskan persiapan GRE dengan latihan rutin dan "
            "evaluasi bagian yang masih lemah."
        )

    # TOEFL
    if toefl >= 100:
        analysis.append({
            "title": "TOEFL Score",
            "status": "success",
            "label": "Sangat Baik",
            "description": "Kemampuan bahasa Inggris tergolong kuat "
                           "dan menjadi salah satu aspek positif profil."
        })
    elif toefl >= 90:
        analysis.append({
            "title": "TOEFL Score",
            "status": "info",
            "label": "Cukup Baik",
            "description": "Skor TOEFL cukup baik. Peningkatan "
                           "masih dapat memperkuat aplikasi."
        })
        recommendations.append(
            "Tingkatkan skor TOEFL, terutama pada kemampuan membaca, "
            "mendengarkan, menulis, dan berbicara."
        )
    else:
        analysis.append({
            "title": "TOEFL Score",
            "status": "danger",
            "label": "Perlu Peningkatan",
            "description": "Skor TOEFL masih perlu ditingkatkan "
                           "dan perlu disesuaikan dengan persyaratan "
                           "universitas tujuan."
        })
        recommendations.append(
            "Tingkatkan kemampuan bahasa Inggris dan persiapkan "
            "ujian TOEFL kembali."
        )

    # CGPA
    if cgpa >= 8.5:
        analysis.append({
            "title": "IPK / CGPA",
            "status": "success",
            "label": "Sangat Baik",
            "description": "Performa akademik tergolong sangat baik "
                           "dan menjadi salah satu kekuatan profil."
        })
    elif cgpa >= 7:
        analysis.append({
            "title": "IPK / CGPA",
            "status": "info",
            "label": "Cukup Baik",
            "description": "Performa akademik cukup baik. "
                           "Pertahankan konsistensi nilai."
        })
        recommendations.append(
            "Pertahankan konsistensi nilai akademik dan tingkatkan "
            "prestasi pada mata kuliah yang relevan."
        )
    else:
        analysis.append({
            "title": "IPK / CGPA",
            "status": "danger",
            "label": "Perlu Peningkatan",
            "description": "Nilai akademik masih dapat ditingkatkan "
                           "untuk memperkuat profil pendidikan."
        })
        recommendations.append(
            "Tingkatkan konsistensi prestasi akademik dan nilai CGPA."
        )

    # University Rating
    if university == 5:
        analysis.append({
            "title": "Universitas Tujuan",
            "status": "warning",
            "label": "Persaingan Tinggi",
            "description": "Universitas yang dipilih memiliki "
                           "tingkat prestise sangat tinggi. "
                           "Persaingan penerimaan berpotensi ketat."
        })
        recommendations.append(
            "Pertimbangkan juga universitas alternatif dengan "
            "tingkat persaingan yang berbeda."
        )
    elif university >= 4:
        analysis.append({
            "title": "Universitas Tujuan",
            "status": "warning",
            "label": "Kompetitif",
            "description": "Universitas tujuan memiliki tingkat "
                           "prestise tinggi sehingga persiapan "
                           "aplikasi perlu diperhatikan."
        })
    else:
        analysis.append({
            "title": "Universitas Tujuan",
            "status": "info",
            "label": "Pilihan Alternatif",
            "description": "Tingkat prestise universitas berada "
                           "di bawah kategori tertinggi. "
                           "Tetap perhatikan persyaratan seleksi."
        })

    # SOP
    if sop >= 4:
        analysis.append({
            "title": "Statement of Purpose (SOP)",
            "status": "success",
            "label": "Baik",
            "description": "Kualitas SOP tergolong baik dan "
                           "dapat menggambarkan motivasi serta "
                           "tujuan studi."
        })
    elif sop >= 3:
        analysis.append({
            "title": "Statement of Purpose (SOP)",
            "status": "info",
            "label": "Cukup",
            "description": "SOP sudah cukup baik, tetapi "
                           "masih dapat diperkuat dengan tujuan "
                           "akademik yang lebih spesifik."
        })
        recommendations.append(
            "Perjelas motivasi, alasan memilih program studi, "
            "pengalaman, dan rencana karier dalam SOP."
        )
    else:
        analysis.append({
            "title": "Statement of Purpose (SOP)",
            "status": "danger",
            "label": "Perlu Perbaikan",
            "description": "Kualitas SOP masih perlu ditingkatkan "
                           "agar tujuan dan motivasi studi lebih meyakinkan."
        })
        recommendations.append(
            "Susun ulang SOP dengan menjelaskan motivasi, "
            "tujuan studi, pengalaman, dan rencana karier."
        )

    # LOR
    if lor >= 4:
        analysis.append({
            "title": "Letter of Recommendation (LOR)",
            "status": "success",
            "label": "Baik",
            "description": "Kualitas surat rekomendasi tergolong baik "
                           "dan dapat mendukung aplikasi."
        })
    elif lor >= 3:
        analysis.append({
            "title": "Letter of Recommendation (LOR)",
            "status": "info",
            "label": "Cukup",
            "description": "Surat rekomendasi cukup baik, tetapi "
                           "dapat diperkuat dengan pencapaian yang lebih konkret."
        })
        recommendations.append(
            "Perkuat surat rekomendasi dengan pencapaian akademik "
            "dan kemampuan yang dijelaskan secara spesifik."
        )
    else:
        analysis.append({
            "title": "Letter of Recommendation (LOR)",
            "status": "danger",
            "label": "Perlu Perbaikan",
            "description": "Kualitas surat rekomendasi masih perlu "
                           "ditingkatkan agar kemampuan akademik "
                           "lebih tergambarkan."
        })
        recommendations.append(
            "Mintalah surat rekomendasi dari dosen atau pembimbing "
            "yang mengenal kemampuan akademik secara langsung."
        )

    # Research
    if research == 1:
        analysis.append({
            "title": "Pengalaman Riset",
            "status": "success",
            "label": "Memiliki Pengalaman",
            "description": "Pengalaman riset dapat menjadi nilai tambah "
                           "dalam menunjukkan kemampuan penelitian "
                           "dan pemahaman akademik."
        })
    else:
        analysis.append({
            "title": "Pengalaman Riset",
            "status": "warning",
            "label": "Belum Ada",
            "description": "Belum memiliki pengalaman riset. "
                           "Pengalaman penelitian dapat dikembangkan "
                           "untuk memperkuat profil akademik."
        })
        recommendations.append(
            "Pertimbangkan mengikuti proyek penelitian, "
            "publikasi ilmiah, atau kegiatan akademik yang relevan."
        )

    # Kesimpulan hasil prediksi
    if chance >= 80:
        conclusion = (
            "Profil akademik menunjukkan estimasi peluang penerimaan "
            "yang sangat tinggi. Pertahankan kualitas akademik dan "
            "pastikan seluruh dokumen aplikasi memenuhi persyaratan."
        )
    elif chance >= 65:
        conclusion = (
            "Profil akademik menunjukkan estimasi peluang penerimaan "
            "yang tinggi. Beberapa aspek masih dapat ditingkatkan "
            "untuk memperkuat aplikasi."
        )
    elif chance >= 50:
        conclusion = (
            "Profil akademik menunjukkan estimasi peluang penerimaan "
            "sedang. Perhatikan aspek yang masih perlu diperbaiki "
            "sebelum mengajukan aplikasi."
        )
    else:
        conclusion = (
            "Berdasarkan hasil estimasi model, peluang penerimaan "
            "masih tergolong rendah. Beberapa komponen profil akademik "
            "dan dokumen aplikasi perlu mendapatkan perhatian lebih."
        )

    if not recommendations:
        recommendations.append(
            "Pertahankan prestasi akademik dan sesuaikan seluruh "
            "dokumen aplikasi dengan persyaratan universitas tujuan."
        )

    return {
        "conclusion": conclusion,
        "analysis": analysis,
        "recommendations": recommendations
    }


# ==========================================
# HALAMAN UTAMA
# ==========================================

@app.get("/")
def index():
    return render_template("index.html", metrics=metrics)


# ==========================================
# API PREDIKSI
# ==========================================

@app.post("/api/predict")
def predict():

    data = request.get_json(silent=True) or {}
    row = {}

    for f, (lo, hi) in RULES.items():
        try:
            v = float(data[f])
        except (KeyError, TypeError, ValueError):
            return jsonify(
                error=f"Nilai '{f}' tidak valid."
            ), 400

        if not lo <= v <= hi:
            return jsonify(
                error=f"'{f}' harus antara {lo} dan {hi}."
            ), 400

        row[f] = v

    prediction = float(
        model.predict(
            pd.DataFrame([row])[metrics["features"]]
        )[0]
    )

    chance = round(
        min(max(prediction, 0), 1) * 100,
        1
    )

    result = generate_analysis(row, chance)

    return jsonify(
        chance=chance,
        category=category(chance),
        conclusion=result["conclusion"],
        analysis=result["analysis"],
        recommendations=result["recommendations"]
    )


# ==========================================
# METRIK MODEL
# ==========================================

@app.get("/api/metrics")
def get_metrics():
    return jsonify(metrics)


if __name__ == "__main__":
    app.run(debug=True)
