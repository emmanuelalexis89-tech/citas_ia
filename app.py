# -*- coding: utf-8 -*-
"""
REBOOT — Servicio Técnico de Computadoras
Sistema de Citas Inteligente (Proyecto de Inteligencia Artificial)

Arquitectura híbrida de IA:
  1. Sistema experto basado en reglas (alta precisión, prioridad).
  2. Machine Learning supervisado (TF-IDF + Naive Bayes) como respaldo.
  3. NLP basado en reglas para extraer fecha, hora y nombre del cliente.
  4. Motor de inferencia de disponibilidad de horarios.

100% local: no requiere API keys ni conexión a internet para funcionar.
"""

import streamlit as st
import pandas as pd
from datetime import datetime

from motor_ia import (
    NOMBRE_NEGOCIO,
    ESLOGAN_NEGOCIO,
    TELEFONO_CONTACTO,
    TELEFONO_WHATSAPP,
    CATALOGO_SERVICIOS,
    DATOS_ENTRENAMIENTO,
    entrenar_clasificador,
    procesar_solicitud,
    existe_conflicto,
    sugerir_siguiente_horario,
    HORARIO_APERTURA,
    HORARIO_CIERRE,
)

# =========================================================
# CONFIGURACIÓN DE PÁGINA
# =========================================================
st.set_page_config(
    page_title=f"{NOMBRE_NEGOCIO} · Servicio Técnico",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================================
# ESTILOS — Identidad visual "REBOOT"
# Paleta: navy de circuito + cian voltaje + ámbar de cautín
# Tipografía: Space Grotesk (display) + Inter (texto) + JetBrains Mono (datos)
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --navy: #0D1321;
    --panel: #161F30;
    --panel-border: #232E45;
    --cyan: #22D3EE;
    --amber: #F5A524;
    --white: #EDF2F7;
    --fog: #8B98AC;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: var(--navy); color: var(--white); }

h1, h2, h3, .hero-title { font-family: 'Space Grotesk', sans-serif !important; }

/* ---------- HERO ---------- */
.hero-wrap {
    background: linear-gradient(135deg, #0D1321 0%, #131C2E 60%, #0D1321 100%);
    border: 1px solid var(--panel-border);
    border-radius: 20px;
    padding: 42px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    color: var(--cyan);
    font-size: 0.82rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    color: var(--white);
    margin: 0 0 10px 0;
    line-height: 1.1;
}
.hero-title span { color: var(--cyan); }
.hero-sub {
    color: var(--fog);
    font-size: 1.05rem;
    max-width: 620px;
    margin-bottom: 20px;
}
.hero-phone {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: rgba(245, 165, 36, 0.1);
    border: 1px solid rgba(245, 165, 36, 0.4);
    color: var(--amber);
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    font-size: 1.05rem;
    padding: 10px 18px;
    border-radius: 10px;
}

/* ---------- SERVICE CARDS ---------- */
.servicio-card {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 14px;
    padding: 18px 16px;
    height: 100%;
    transition: border-color 0.2s ease;
}
.servicio-card:hover { border-color: var(--cyan); }
.servicio-icono { font-size: 1.6rem; margin-bottom: 8px; }
.servicio-nombre {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    color: var(--white);
    font-size: 0.98rem;
    margin-bottom: 6px;
}
.servicio-desc { color: var(--fog); font-size: 0.85rem; line-height: 1.4; }

/* ---------- TICKET DE SERVICIO (elemento distintivo) ---------- */
.ticket {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 16px;
    overflow: hidden;
    margin: 18px 0;
}
.ticket-head {
    background: rgba(34, 211, 238, 0.08);
    border-bottom: 1px dashed var(--panel-border);
    padding: 14px 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.ticket-num {
    font-family: 'JetBrains Mono', monospace;
    color: var(--cyan);
    font-size: 0.82rem;
    letter-spacing: 0.05em;
}
.ticket-body { padding: 20px 22px; }
.ticket-row {
    display: flex;
    justify-content: space-between;
    padding: 9px 0;
    border-bottom: 1px solid var(--panel-border);
    font-size: 0.95rem;
}
.ticket-row:last-child { border-bottom: none; }
.ticket-label { color: var(--fog); }
.ticket-value { color: var(--white); font-weight: 600; text-align: right; }

/* ---------- BADGES ---------- */
.badge-ok {
    background-color: rgba(34, 211, 238, 0.12); color: var(--cyan);
    border: 1px solid rgba(34, 211, 238, 0.35);
    padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
}
.badge-warn {
    background-color: rgba(245, 165, 36, 0.12); color: var(--amber);
    border: 1px solid rgba(245, 165, 36, 0.35);
    padding: 4px 12px; border-radius: 20px; font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
}
.badge-method {
    background-color: rgba(139, 152, 172, 0.12); color: var(--fog);
    padding: 3px 10px; border-radius: 20px; font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ---------- METRICS / MISC ---------- */
div[data-testid="stMetric"] {
    background-color: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 12px;
    padding: 14px 16px;
}
div[data-testid="stMetricValue"] { color: var(--white); }
div[data-testid="stMetricLabel"] { color: var(--fog); }

.stButton>button {
    border-radius: 8px;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
}
.stButton>button[kind="primary"] {
    background-color: var(--cyan);
    color: #0D1321;
    border: none;
}

.footer-bar {
    margin-top: 34px;
    padding: 22px 28px;
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
.footer-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    color: var(--white);
    font-size: 1.1rem;
}
.footer-contact {
    font-family: 'JetBrains Mono', monospace;
    color: var(--amber);
    font-size: 0.95rem;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# ENTRENAR MODELO (cacheado)
# =========================================================
@st.cache_resource(show_spinner=False)
def cargar_modelo():
    return entrenar_clasificador()

pipeline_ia = cargar_modelo()

# =========================================================
# ESTADO DE SESIÓN
# =========================================================
if "citas" not in st.session_state:
    st.session_state.citas = pd.DataFrame([
        {"Fecha": "2026-07-29", "Hora": "10:00", "Cliente": "Juan Pérez", "Servicio": "Mantenimiento Preventivo"},
        {"Fecha": "2026-07-29", "Hora": "12:00", "Cliente": "María López", "Servicio": "Eliminación de Virus y Malware"},
    ])

if "resultado_ia" not in st.session_state:
    st.session_state.resultado_ia = None

if "folio_actual" not in st.session_state:
    st.session_state.folio_actual = 1024

# =========================================================
# HERO
# =========================================================
st.markdown(f"""
<div class="hero-wrap">
    <div class="hero-eyebrow">&gt; servicio_tecnico --iniciar</div>
    <div class="hero-title">Tu equipo vuelve a<br><span>arrancar</span> con {NOMBRE_NEGOCIO}</div>
    <div class="hero-sub">{ESLOGAN_NEGOCIO}. Mantenimiento preventivo y correctivo,
    instalación de impresoras, paquetería Office y más — agenda tu cita
    describiendo lo que necesitas, así de fácil.</div>
    <div class="hero-phone">📞 {TELEFONO_CONTACTO}</div>
</div>
""", unsafe_allow_html=True)

tab_cliente, tab_admin, tab_ia = st.tabs([
    "🚀 Agendar Cita", "📊 Panel de Control", "🧠 Cómo funciona la IA"
])

# ---------------------------------------------------------
# TAB CLIENTE
# ---------------------------------------------------------
with tab_cliente:
    st.markdown("### Nuestros servicios")
    cols = st.columns(4)
    for i, (nombre, info) in enumerate(CATALOGO_SERVICIOS.items()):
        with cols[i % 4]:
            st.markdown(f"""
            <div class="servicio-card">
                <div class="servicio-icono">{info['icono']}</div>
                <div class="servicio-nombre">{nombre}</div>
                <div class="servicio-desc">{info['descripcion']}</div>
            </div>
            """, unsafe_allow_html=True)
        if (i + 1) % 4 == 0 and i + 1 < len(CATALOGO_SERVICIOS):
            cols = st.columns(4)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Agenda en segundos")
    st.write("Cuéntanos qué le pasa a tu equipo, como si nos escribieras por WhatsApp.")

    prompt_usuario = st.text_input(
        "Ejemplo: 'Hola, soy Alexis, mi impresora no imprime y la necesito revisar mañana a las 5 de la tarde'",
        key="chat_input",
        label_visibility="collapsed",
        placeholder="Ejemplo: 'Hola, soy Alexis, mi impresora no imprime y la necesito revisar mañana a las 5 de la tarde'",
    )

    procesar = st.button("🔍 Analizar solicitud", type="primary", disabled=not prompt_usuario)

    if procesar and prompt_usuario:
        with st.spinner("🤖 Analizando tu mensaje con IA local..."):
            resultado = procesar_solicitud(pipeline_ia, prompt_usuario, datetime.now())
            st.session_state.resultado_ia = resultado

    if st.session_state.resultado_ia:
        datos = st.session_state.resultado_ia
        faltan_datos = datos["fecha"] is None or datos["hora"] is None

        if faltan_datos:
            st.warning(
                "⚠️ No logré identificar la fecha y/o la hora con certeza. "
                "Intenta ser más específico, por ejemplo: 'para el viernes a las 3 de la tarde'."
            )
        else:
            confianza = datos["confianza_servicio"]
            metodo = datos["metodo_clasificacion"]
            badge_metodo = "Regla experta" if metodo == "reglas" else "Machine Learning"

            folio = f"RB-{st.session_state.folio_actual}"

            st.markdown(f"""
            <div class="ticket">
                <div class="ticket-head">
                    <span class="ticket-num">TICKET #{folio}</span>
                    <span class="badge-{'ok' if confianza >= 60 else 'warn'}">✔ {confianza}% confianza</span>
                </div>
                <div class="ticket-body">
                    <div class="ticket-row"><span class="ticket-label">Cliente</span><span class="ticket-value">{datos['cliente']}</span></div>
                    <div class="ticket-row"><span class="ticket-label">Servicio</span><span class="ticket-value">{datos['servicio']}</span></div>
                    <div class="ticket-row"><span class="ticket-label">Fecha</span><span class="ticket-value">{datos['fecha']}</span></div>
                    <div class="ticket-row"><span class="ticket-label">Hora</span><span class="ticket-value">{datos['hora']}</span></div>
                    <div class="ticket-row"><span class="ticket-label">Clasificado por</span><span class="badge-method">{badge_metodo}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            servicios_disponibles = list(CATALOGO_SERVICIOS.keys())
            servicio_final = st.selectbox(
                "¿El servicio detectado es correcto? Puedes ajustarlo aquí:",
                servicios_disponibles,
                index=servicios_disponibles.index(datos["servicio"]) if datos["servicio"] in servicios_disponibles else 0,
            )

            hay_conflicto = existe_conflicto(st.session_state.citas, datos["fecha"], datos["hora"])
            if hay_conflicto:
                sugerencia = sugerir_siguiente_horario(st.session_state.citas, datos["fecha"], datos["hora"])
                if sugerencia:
                    st.warning(f"⚠️ Ese horario ya está ocupado. El motor de reglas sugiere: **{sugerencia}** el mismo día.")
                else:
                    st.error("⚠️ Ese horario está ocupado y no hay más espacios disponibles ese día.")

            col_confirm, col_cancel = st.columns(2)
            with col_confirm:
                if st.button("✅ Confirmar y Agendar Cita", type="primary", disabled=hay_conflicto):
                    nueva_fila = {
                        "Fecha": datos["fecha"],
                        "Hora": datos["hora"],
                        "Cliente": datos["cliente"],
                        "Servicio": servicio_final,
                    }
                    st.session_state.citas = pd.concat(
                        [st.session_state.citas, pd.DataFrame([nueva_fila])],
                        ignore_index=True,
                    )
                    st.session_state.resultado_ia = None
                    st.session_state.folio_actual += 1
                    st.toast(f"¡Cita agendada con éxito! Folio RB-{st.session_state.folio_actual - 1}", icon="🎉")
                    st.rerun()
            with col_cancel:
                if st.button("❌ Descartar"):
                    st.session_state.resultado_ia = None
                    st.rerun()

# ---------------------------------------------------------
# TAB ADMIN
# ---------------------------------------------------------
with tab_admin:
    st.subheader("Citas Agendadas Activas")
    df_citas = st.session_state.citas.reset_index(drop=True)

    if df_citas.empty:
        st.info("No hay citas agendadas todavía.")
    else:
        st.dataframe(df_citas, use_container_width=True)

        st.markdown("### 🗑️ Cancelar una cita")
        opciones = [
            f"{i} | {row['Fecha']} {row['Hora']} - {row['Cliente']} ({row['Servicio']})"
            for i, row in df_citas.iterrows()
        ]
        seleccion = st.selectbox(
            "Selecciona la cita a cancelar", opciones, index=None, placeholder="Elige una cita..."
        )
        if seleccion and st.button("Cancelar cita seleccionada"):
            idx = int(seleccion.split(" | ")[0])
            st.session_state.citas = df_citas.drop(index=idx).reset_index(drop=True)
            st.toast("Cita cancelada.", icon="🗑️")
            st.rerun()

        st.download_button(
            "⬇️ Descargar citas (CSV)",
            data=df_citas.to_csv(index=False).encode("utf-8"),
            file_name=f"citas_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total de Citas", len(st.session_state.citas))
    col2.metric("Horario de atención", f"{HORARIO_APERTURA} - {HORARIO_CIERRE}")
    col3.metric("Estado del sistema de IA", "Activo (local) ✅")

# ---------------------------------------------------------
# TAB EXPLICACIÓN DE LA IA
# ---------------------------------------------------------
with tab_ia:
    st.subheader("🧠 Arquitectura del sistema de Inteligencia Artificial")

    st.markdown("""
Este sistema usa una arquitectura **híbrida** para maximizar la precisión al
clasificar el servicio solicitado, combinando **cuatro** técnicas de IA:

**1. Sistema Experto Basado en Reglas — capa 1 (prioridad)**
- Diccionario de palabras y frases clave por categoría de servicio
- Si el mensaje contiene un término inequívoco ("impresora", "office", "virus",
  "no enciende"), se clasifica de inmediato con **97% de confianza**
- Garantiza precisión en los casos más comunes y evidentes

**2. Aprendizaje Automático Supervisado (Machine Learning) — capa 2 (respaldo)**
- Algoritmo: **Naive Bayes Multinomial** sobre representación **TF-IDF** (n-gramas 1-2)
- Entra en acción solo si ninguna regla coincide, generalizando frases
  menos directas o redactadas de forma distinta

**3. Procesamiento de Lenguaje Natural (NLP) basado en reglas**
- Extracción de **fecha** ("mañana", "el viernes", "en 3 días", "15/08")
- Extracción de **hora** ("a las 5 de la tarde", "10am", "mediodía")
- Extracción del **nombre del cliente** por patrones lingüísticos en español

**4. Motor de Inferencia de Disponibilidad**
- Verifica conflictos de horario contra la agenda existente
- Si hay conflicto, recorre el horario laboral en bloques para sugerir
  el siguiente espacio libre

Este diseño combinado (reglas + ML) es **intencional**: las reglas garantizan
alta precisión en los casos evidentes, y el modelo de ML actúa como red de
seguridad para frases no anticipadas.
    """)

    st.markdown("### 📊 Datos de entrenamiento del clasificador (capa de respaldo)")
    for categoria, ejemplos in DATOS_ENTRENAMIENTO.items():
        with st.expander(f"{categoria} ({len(ejemplos)} ejemplos)"):
            for ej in ejemplos:
                st.write(f"- {ej}")

# =========================================================
# FOOTER
# =========================================================
st.markdown(f"""
<div class="footer-bar">
    <div class="footer-brand">🖥️ {NOMBRE_NEGOCIO}</div>
    <div class="footer-contact">📞 Contáctanos: {TELEFONO_CONTACTO} · WhatsApp: {TELEFONO_WHATSAPP}</div>
</div>
""", unsafe_allow_html=True)