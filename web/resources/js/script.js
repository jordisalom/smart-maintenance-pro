const API_URL = "http://localhost:8000";

// Simulación de valores de sensores para el dashboard
function updateSensors() {
    document.getElementById('val-rms').innerText = (Math.random() * 2.5).toFixed(2);
    document.getElementById('val-kurtosis').innerText = (Math.random() * 5).toFixed(2);
    document.getElementById('val-temp').innerText = (40 + Math.random() * 25).toFixed(1) + "°C";
}

async function checkHealth() {
    try {
        const resp = await fetch(`${API_URL}/health`);
        const data = await resp.json();
        document.getElementById('api-status').innerText = "API: ONLINE";
        document.getElementById('api-status').style.color = "#2ecc71";
    } catch (e) {
        document.getElementById('api-status').innerText = "API: OFFLINE";
        document.getElementById('api-status').style.color = "#ff4d4d";
    }
}

async function runInference() {
    const rmsText = document.getElementById('val-rms').innerText;
    const kurtosisText = document.getElementById('val-kurtosis').innerText;
    const tempText = document.getElementById('val-temp').innerText.replace("°C", "");

    const rms = parseFloat(rmsText);
    const kurtosis = parseFloat(kurtosisText);
    const temp = parseFloat(tempText);

    // Validación preventiva (Módulo 1: Manejo robusto de errores)
    if (isNaN(rms) || isNaN(kurtosis) || isNaN(temp)) {
        console.error("Error: Datos de sensores inválidos (NaN).");
        alert("Los sensores aún no han capturado datos válidos.");
        return;
    }

    const formData = new FormData();
    formData.append('rms', rms);
    formData.append('kurtosis', kurtosis);
    formData.append('temperature', temp);
    formData.append('image', new Blob([""], { type: 'image/png' }), "inspeccion.png");

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
        });
        const result = await response.json();
        renderAlert(result.prediction);
    } catch (error) {
        console.error("Error en predicción:", error);
    }
}

function renderAlert(prediction) {
    const container = document.getElementById('alert-container');
    const recContent = document.getElementById('rec-content');

    // Crear elemento de alerta
    const alertDiv = document.createElement('div');
    const severity = prediction.priority === "ALTA" ? "CRITICAL" : "WARNING";
    alertDiv.className = `alert-item alert-${severity}`;
    alertDiv.innerHTML = `<strong>${prediction.status}</strong><br>Prioridad: ${prediction.priority}`;

    container.prepend(alertDiv);
    recContent.innerHTML = `<p><strong>Acción:</strong> ${prediction.recommendation}</p>
                            <small>Latencia: ${prediction.metrics ? 'Analizada' : '--'}</small>`;
}

// Inicialización
setInterval(updateSensors, 3000);
setInterval(checkHealth, 5000);
document.getElementById('btn-predict').addEventListener('click', runInference);
checkHealth();