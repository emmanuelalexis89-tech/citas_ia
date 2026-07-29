# -*- coding: utf-8 -*-
"""
motor_ia.py
Motor de Inteligencia Artificial del sistema de citas — REBOOT Servicio Técnico.

Combina TRES técnicas de IA vistas en la materia, en un esquema HÍBRIDO
que prioriza precisión:

1. Sistema Experto Basado en Reglas (capa 1, prioridad alta): un
   diccionario de palabras clave por categoría de servicio. Si el
   mensaje del cliente contiene un término inequívoco ("impresora",
   "office", "virus", "no enciende", etc.) se clasifica de inmediato
   con alta confianza, sin ambigüedad.

2. Aprendizaje Supervisado (Machine Learning, capa 2, respaldo): si
   ninguna regla coincide, un modelo TF-IDF + Naive Bayes Multinomial,
   entrenado con frases de ejemplo, clasifica el servicio por similitud
   de lenguaje natural.

3. Procesamiento de Lenguaje Natural basado en reglas: extracción de
   fecha, hora y nombre del cliente mediante expresiones regulares y
   heurísticas lingüísticas en español.

4. Motor de inferencia de disponibilidad: valida conflictos de horario
   y sugiere el siguiente espacio libre.

Este diseño híbrido (reglas + ML) es intencional: las reglas garantizan
precisión en los casos más comunes y evidentes, mientras que el modelo
de ML generaliza ante frases menos directas. Todo funciona 100%
localmente, sin depender de ninguna API externa.
"""

import re
from datetime import datetime, timedelta, date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# =========================================================
# 1. CONFIGURACIÓN DEL NEGOCIO
# =========================================================

NOMBRE_NEGOCIO = "REBOOT"
ESLOGAN_NEGOCIO = "Servicio Técnico de Computadoras · Preventivo y Correctivo"
TELEFONO_CONTACTO = "729 130 5364"
TELEFONO_WHATSAPP = "7291305364"

# Catálogo de servicios que ofrece el negocio (para mostrar en la página)
CATALOGO_SERVICIOS = {
    "Mantenimiento Preventivo": {
        "icono": "🧹",
        "descripcion": "Limpieza interna, cambio de pasta térmica y revisión general para evitar fallas futuras.",
    },
    "Mantenimiento Correctivo": {
        "icono": "🛠️",
        "descripcion": "Diagnóstico y reparación de fallas: no enciende, pantalla azul, se apaga solo, sobrecalentamiento.",
    },
    "Instalación de Controladores de Impresora": {
        "icono": "🖨️",
        "descripcion": "Configuración de impresoras y escáneres, instalación de drivers y solución de errores de impresión.",
    },
    "Instalación de Paquetería Office": {
        "icono": "📄",
        "descripcion": "Instalación y activación de Word, Excel, PowerPoint y demás herramientas de Office.",
    },
    "Eliminación de Virus y Malware": {
        "icono": "🛡️",
        "descripcion": "Limpieza de virus, malware y programas maliciosos que hacen lenta o insegura tu computadora.",
    },
    "Formateo e Instalación de Sistema Operativo": {
        "icono": "💽",
        "descripcion": "Formateo completo, respaldo de información e instalación limpia de Windows.",
    },
    "Diagnóstico General": {
        "icono": "🔍",
        "descripcion": "Revisión integral cuando no estás seguro de qué le pasa a tu equipo.",
    },
}


# =========================================================
# 2. CAPA 1: REGLAS EXPERTAS (alta precisión, prioridad)
# =========================================================
# Si el texto contiene alguno de estos términos, se clasifica de
# inmediato con alta confianza, sin pasar por el modelo de ML.
# El orden importa: las reglas más específicas van primero.

REGLAS_PALABRAS_CLAVE = [
    ("Instalación de Controladores de Impresora", [
        "impresora", "imprimir", "escaner", "escáner", "escanear",
        "controlador de impresora", "driver de impresora", "no imprime",
    ]),
    ("Instalación de Paquetería Office", [
        "office", "paqueteria office", "paquetería office", "microsoft word",
        "instalar word", "instalar excel", "instalar powerpoint",
        "activar office", "licencia de office",
    ]),
    ("Eliminación de Virus y Malware", [
        "virus", "malware", "antivirus", "spyware", "ransomware",
        "esta muy lento", "está muy lento", "esta muy lenta", "está muy lenta",
        "esta lento", "está lento", "esta lenta", "está lenta",
        "muy lenta", "muy lento", "tan lenta", "tan lento",
        "programas raros", "publicidad no deseada", "popups", "pop ups",
    ]),
    ("Formateo e Instalación de Sistema Operativo", [
        "formatear", "formateo", "reinstalar windows", "instalar windows",
        "sistema operativo", "reinstalar el sistema", "actualizar a windows",
    ]),
    ("Mantenimiento Correctivo", [
        "no enciende", "no prende", "no arranca", "pantalla azul",
        "se apaga solo", "se apaga sola", "no carga", "se calienta mucho",
        "ventilador hace ruido", "no da imagen", "no da video",
        "se queda pegada", "se congela", "esta descompuesta",
        "está descompuesta", "no funciona", "se reinicia sola",
    ]),
    ("Mantenimiento Preventivo", [
        "mantenimiento preventivo", "limpieza interna", "limpieza de polvo",
        "pasta termica", "pasta térmica", "servicio preventivo",
        "limpieza general", "mantenimiento general",
    ]),
]


def clasificar_por_reglas(texto: str):
    """Capa 1: intenta clasificar por coincidencia exacta de palabras clave."""
    t = texto.lower()
    for categoria, palabras in REGLAS_PALABRAS_CLAVE:
        for palabra in palabras:
            if palabra in t:
                return categoria, 0.97  # alta confianza: regla explícita
    return None, None


# =========================================================
# 3. CAPA 2: MACHINE LEARNING (respaldo, generaliza frases nuevas)
# =========================================================

DATOS_ENTRENAMIENTO = {
    "Mantenimiento Preventivo": [
        "quiero un mantenimiento para mi computadora",
        "necesito que le hagan servicio a mi pc antes de que falle",
        "quiero que revisen mi laptop por dentro",
        "mi computadora tiene mucho polvo adentro",
        "quiero un servicio para que mi equipo dure mas",
        "necesito cambiar la pasta termica del procesador",
        "quiero prevenir que mi computadora se dañe",
        "mi laptop hace mucho ruido de ventilador quiero revision",
    ],
    "Mantenimiento Correctivo": [
        "mi computadora no enciende",
        "se me descompuso la laptop",
        "mi pc se apaga sola de repente",
        "la pantalla se pone azul y se reinicia",
        "mi computadora no prende desde ayer",
        "se calienta mucho mi laptop y se apaga",
        "mi equipo se queda pegado todo el tiempo",
        "no carga la bateria de mi laptop",
        "mi computadora se reinicia sola constantemente",
    ],
    "Instalación de Controladores de Impresora": [
        "necesito instalar mi impresora",
        "mi impresora no imprime",
        "quiero configurar el escaner",
        "no reconoce la impresora en la computadora",
        "necesito el driver de mi impresora",
        "quiero conectar mi impresora nueva",
        "mi impresora no aparece en la computadora",
    ],
    "Instalación de Paquetería Office": [
        "necesito instalar office en mi laptop",
        "quiero que me instalen word y excel",
        "no tengo powerpoint instalado",
        "necesito activar mi licencia de office",
        "quiero paqueteria office para trabajar",
        "mi computadora no tiene ningun programa de oficina",
    ],
    "Eliminación de Virus y Malware": [
        "creo que mi computadora tiene un virus",
        "me salen muchos anuncios y ventanas solas",
        "mi pc esta muy lenta desde hace unos dias",
        "quiero que le quiten el virus a mi laptop",
        "instalaron algo raro en mi computadora sin permiso",
        "necesito un antivirus para mi equipo",
        "mi navegador abre paginas raras solo",
    ],
    "Formateo e Instalación de Sistema Operativo": [
        "quiero formatear mi computadora",
        "necesito reinstalar windows",
        "mi laptop necesita un sistema operativo nuevo",
        "quiero borrar todo e instalar windows de nuevo",
        "necesito actualizar mi sistema operativo",
        "mi pc ya no sirve como esta necesito formatearla",
    ],
    "Diagnóstico General": [
        "no se que tiene mi computadora",
        "mi laptop tiene algo raro y no se que es",
        "necesito que revisen mi equipo no se cual es el problema",
        "quiero un diagnostico completo de mi pc",
        "mi computadora funciona mal y no se por que",
        "necesito saber que le pasa a mi laptop",
    ],
}


def _construir_dataset():
    textos, etiquetas = [], []
    for categoria, ejemplos in DATOS_ENTRENAMIENTO.items():
        for ejemplo in ejemplos:
            textos.append(ejemplo)
            etiquetas.append(categoria)
    return textos, etiquetas


def entrenar_clasificador():
    """Entrena y devuelve el pipeline TF-IDF + Naive Bayes (capa de respaldo)."""
    textos, etiquetas = _construir_dataset()
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="word")),
        ("clf", MultinomialNB(alpha=0.3)),
    ])
    pipeline.fit(textos, etiquetas)
    return pipeline


def _clasificar_con_ml(pipeline, texto: str):
    texto = texto.lower()
    proba = pipeline.predict_proba([texto])[0]
    clases = pipeline.classes_
    idx_max = proba.argmax()
    return str(clases[idx_max]), float(proba[idx_max])


def clasificar_servicio(pipeline, texto: str):
    """
    Clasificador híbrido: primero intenta reglas expertas (capa 1,
    alta precisión); si no hay coincidencia, recurre al modelo de
    Machine Learning (capa 2) como respaldo.
    Devuelve (servicio_predicho, confianza 0-1, metodo_usado).
    """
    categoria_regla, confianza_regla = clasificar_por_reglas(texto)
    if categoria_regla:
        return categoria_regla, confianza_regla, "reglas"

    categoria_ml, confianza_ml = _clasificar_con_ml(pipeline, texto)
    return categoria_ml, confianza_ml, "machine_learning"


# =========================================================
# 4. EXTRACCIÓN DE ENTIDADES (NLP basado en reglas)
# =========================================================

DIAS_SEMANA = {
    "lunes": 0, "martes": 1, "miercoles": 2, "miércoles": 2,
    "jueves": 3, "viernes": 4, "sabado": 5, "sábado": 5, "domingo": 6,
}

_STOPWORDS_NOMBRE = {
    "y", "e", "que", "quiero", "necesito", "para", "el", "la", "los",
    "las", "un", "una", "unos", "unas", "de", "del", "mi", "me", "se",
    "cliente",
}


def extraer_nombre(texto: str) -> str:
    patrones = [
        r"me llamo ([a-záéíóúñ]+(?:\s[a-záéíóúñ]+){0,2})",
        r"mi nombre es ([a-záéíóúñ]+(?:\s[a-záéíóúñ]+){0,2})",
        r"soy ([a-záéíóúñ]+(?:\s[a-záéíóúñ]+){0,2})(?:,|\s|$)",
    ]
    t = texto.lower()
    for patron in patrones:
        m = re.search(patron, t)
        if not m:
            continue
        palabras = m.group(1).strip().split()
        nombre_valido = []
        for palabra in palabras:
            if palabra in _STOPWORDS_NOMBRE:
                break
            nombre_valido.append(palabra)
        if nombre_valido:
            return " ".join(nombre_valido).title()
    return "Cliente General"


def extraer_fecha(texto: str, ahora: datetime = None) -> date:
    t = texto.lower()
    ahora = ahora or datetime.now()

    t_fecha = re.sub(r"(de la|por la)\s+mañana", "", t)

    if "pasado mañana" in t_fecha or "pasado manana" in t_fecha:
        return (ahora + timedelta(days=2)).date()

    m = re.search(r"en\s+(\d+)\s+d[ií]as?", t_fecha)
    if m:
        return (ahora + timedelta(days=int(m.group(1)))).date()

    if "mañana" in t_fecha or "manana" in t_fecha:
        return (ahora + timedelta(days=1)).date()

    if re.search(r"\bhoy\b", t_fecha):
        return ahora.date()

    m = re.search(r"(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{2,4}))?", t)
    if m:
        dia, mes = int(m.group(1)), int(m.group(2))
        anio = int(m.group(3)) if m.group(3) else ahora.year
        if anio < 100:
            anio += 2000
        try:
            fecha_calc = datetime(anio, mes, dia).date()
            if fecha_calc < ahora.date():
                fecha_calc = datetime(anio + 1, mes, dia).date()
            return fecha_calc
        except ValueError:
            pass

    for dia_nombre, idx in DIAS_SEMANA.items():
        if re.search(rf"\b{dia_nombre}\b", t_fecha):
            delta = (idx - ahora.weekday()) % 7
            delta = delta if delta != 0 else 7
            return (ahora + timedelta(days=delta)).date()

    return None


def extraer_hora(texto: str):
    t = texto.lower()

    if "medio dia" in t or "mediodía" in t or "mediodia" in t:
        return "12:00"
    if "medianoche" in t:
        return "00:00"

    m = re.search(
        r"(?:a las|para las|alas|a la)\s*(\d{1,2})(?::(\d{2}))?\s*"
        r"(am|pm|a\.m\.|p\.m\.)?"
        r"((?:\s*\w+){0,4})",
        t,
    )
    if not m:
        m = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)?", t)
        if not m:
            return None

    hora = int(m.group(1))
    minutos = int(m.group(2)) if m.group(2) else 0
    marcador = m.group(3) or ""
    contexto = m.group(4) if m.lastindex and m.lastindex >= 4 else ""

    es_pm = "pm" in marcador or "p.m" in marcador
    es_am = "am" in marcador or "a.m" in marcador

    if not es_pm and not es_am and contexto:
        if "tarde" in contexto or "noche" in contexto:
            es_pm = True
        elif "mañana" in contexto or "manana" in contexto:
            es_am = True

    if not (1 <= hora <= 23):
        return None

    if es_pm and hora != 12:
        hora += 12
    if es_am and hora == 12:
        hora = 0
    if not es_pm and not es_am and 1 <= hora <= 7:
        hora += 12

    return f"{hora:02d}:{minutos:02d}"


def procesar_solicitud(pipeline, texto: str, ahora: datetime = None):
    """
    Función principal: combina clasificación híbrida (reglas + ML) con
    extracción de entidades NLP. Devuelve un diccionario con toda la
    información detectada.
    """
    servicio, confianza, metodo = clasificar_servicio(pipeline, texto)
    fecha = extraer_fecha(texto, ahora)
    hora = extraer_hora(texto)
    nombre = extraer_nombre(texto)

    return {
        "cliente": nombre,
        "servicio": servicio,
        "confianza_servicio": round(confianza * 100, 1),
        "metodo_clasificacion": metodo,
        "fecha": fecha.strftime("%Y-%m-%d") if fecha else None,
        "hora": hora,
    }


# =========================================================
# 5. MOTOR DE REGLAS: DISPONIBILIDAD DE HORARIOS
# =========================================================

HORARIO_APERTURA = "09:00"
HORARIO_CIERRE = "19:00"
DURACION_CITA_MIN = 60


def existe_conflicto(citas_df, fecha: str, hora: str) -> bool:
    if citas_df.empty:
        return False
    return ((citas_df["Fecha"] == fecha) & (citas_df["Hora"] == hora)).any()


def sugerir_siguiente_horario(citas_df, fecha: str, hora: str) -> str:
    try:
        actual = datetime.strptime(f"{fecha} {hora}", "%Y-%m-%d %H:%M")
    except ValueError:
        return None

    apertura = datetime.strptime(f"{fecha} {HORARIO_APERTURA}", "%Y-%m-%d %H:%M")
    cierre = datetime.strptime(f"{fecha} {HORARIO_CIERRE}", "%Y-%m-%d %H:%M")

    candidato = max(actual, apertura)
    while candidato < cierre:
        hora_str = candidato.strftime("%H:%M")
        if not existe_conflicto(citas_df, fecha, hora_str):
            return hora_str
        candidato += timedelta(minutes=DURACION_CITA_MIN)

    return None