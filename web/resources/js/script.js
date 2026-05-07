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
    const rms = parseFloat(document.getElementById('val-rms').innerText);
    const kurtosis = parseFloat(document.getElementById('val-kurtosis').innerText);
    const temp = parseFloat(document.getElementById('val-temp').innerText);

    // En un sistema real, aquí se capturaría un blob de la cámara edge
    // Simulamos el envío de una imagen vacía para la predicción multimodal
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