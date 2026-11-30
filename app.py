import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Akıllı Atık Sınıflandırma Asistanı", page_icon="♻️", layout="centered")

st.title("♻️ Yapay Zeka Destekli Atık Tanıma ve Geri Dönüşüm Asistanı")
st.write("Bir atık fotoğrafı yükleyin veya kameranızı kullanarak taratın; yapay zeka türünü sınıflandırsın ve geri dönüşüm bilgisini açıklasın.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("atik_modeli.keras")

model = load_model()

SINIF_BILGILERI = {
    0: {
        "ad": "Karton (Cardboard)",
        "renk": "Mavi Geri Dönüşüm Kutusu",
        "aciklama": "Oluklu mukavva, kargo kutuları ve kalın ambalaj kartonları bu sınıfa girer. Geri dönüşüme atılmadan önce hacim kaplamaması için katlanmalı ve yağ/yemek artığı bulaşmamış kuru kısımları ayrılmalıdır. 1 ton kartonun geri dönüşümü yaklaşık 17 ağacın kesilmesini önler."
    },
    1: {
        "ad": "Cam (Glass)",
        "renk": "Yeşil / Beyaz Cam Kumbarası",
        "aciklama": "Cam şişeler ve kavanozlar kalitesinden hiçbir şey kaybetmeden %100 ve sonsuz kez geri dönüştürülebilir. Kumbaraya atmadan önce kapakları çıkarılmalı ve içi sudan geçirilmelidir. Doğada çözünmesi 4.000 yılı bulabilir."
    },
    2: {
        "ad": "Metal (Metal)",
        "renk": "Gri / Sarı Metal Kutusu",
        "aciklama": "İçecek kutuları (alüminyum) ve konserve kutuları (çelik) yüksek ekonomik değere sahip geri dönüştürülebilir atıklardır. Alüminyumun geri dönüştürülmesi, sıfırdan üretimine kıyasla %95 oranında enerji tasarrufu sağlar."
    },
    3: {
        "ad": "Kağıt (Paper)",
        "renk": "Mavi Kağıt Kutusu",
        "aciklama": "Defter yaprakları, gazeteler, broşürler ve ofis kağıtları bu gruba dahildir. Islanmamış ve plastik kaplamasız olmaları geri dönüşüm verimliliğini artırır. Geri dönüştürülen kağıt, su tüketimini %50'ye kadar azaltır."
    },
    4: {
        "ad": "Plastik (Plastic)",
        "renk": "Sarı Plastik Kutusu",
        "aciklama": "PET su şişeleri, deterjan kutuları ve plastik ambalajlar doğada 450 ile 1000 yıl arasında çözünür. Geri dönüşüme atılmadan önce sıkıştırılarak havası alınmalı ve mümkünse kapakları ayrı toplanmalıdır."
    },
    5: {
        "ad": "Evsel / Geri Dönüştürülemeyen Çöp (Trash)",
        "renk": "Siyah / Gri Evsel Atık Kutusu",
        "aciklama": "Kirlenmiş ambalajlar, tek kullanımlık hijyen ürünleri veya karışık materyalli atıklar mevcut tesislerde doğrudan geri dönüştürülemez. Diğer geri dönüşüm kutularındaki temiz atıkları kirletmemesi için ayrı bertaraf edilmelidir."
    }
}

model_katmanlari = [layer.__class__.__name__.lower() for layer in model.layers]
icerde_rescaling_var = any("rescaling" in k for k in model_katmanlari)

secim = st.radio("Görsel Kaynağı Seçin:", ("📁 Dosyadan Fotoğraf Yükle", "📷 Kamerayla Çek"), horizontal=True)

gorsel = None
if secim == "📁 Dosyadan Fotoğraf Yükle":
    yuklenen = st.file_uploader("Bir görsel seçin (JPG, PNG)", type=["jpg", "jpeg", "png"])
    if yuklenen:
        gorsel = Image.open(yuklenen).convert("RGB")
else:
    kamera = st.camera_input("Atığı kameraya gösterip fotoğraf çekin")
    if kamera:
        gorsel = Image.open(kamera).convert("RGB")

if gorsel is not None:
    st.image(gorsel, caption="Analiz Edilen Görsel", use_container_width=True)
    
    with st.spinner("Yapay zeka görseli sınıflandırıyor..."):
        img_resized = gorsel.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        
        if not icerde_rescaling_var:
            img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
            
        img_array = np.expand_dims(img_array, axis=0)
        
        tahminler = model.predict(img_array)[0]
        en_yuksek_indeks = int(np.argmax(tahminler))
        guven_orani = float(tahminler[en_yuksek_indeks]) * 100
        
        sonuc = SINIF_BILGILERI[en_yuksek_indeks]

    st.success(f"**Tespit Edilen Sınıf:** {sonuc['ad']} — **Güven Oranı:** %{guven_orani:.1f}")
    st.info(f"**Atılması Gereken Kutu:** {sonuc['renk']}")
    st.markdown(f"### 📋 Detaylı Açıklama ve Geri Dönüşüm Rehberi\n{sonuc['aciklama']}")
