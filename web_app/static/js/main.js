const dropZone = document.getElementById('drop-zone');
const videoInput = document.getElementById('video-input');
const processBtn = document.getElementById('process-btn');
const progressContainer = document.getElementById('progress-container');
const progressFill = document.getElementById('progress-fill');
const statusText = document.getElementById('status-text');
const resultContainer = document.getElementById('result-container');
const videoResult = document.getElementById('video-result');
const uploadCard = document.getElementById('upload-card');

let selectedFile = null;

dropZone.onclick = () => videoInput.click();

dropZone.ondragover = (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "#6366f1";
    dropZone.style.background = "rgba(99, 102, 241, 0.1)";
};

dropZone.ondragleave = () => {
    dropZone.style.borderColor = "rgba(99, 102, 241, 0.4)";
    dropZone.style.background = "rgba(99, 102, 241, 0.05)";
};

dropZone.ondrop = (e) => {
    e.preventDefault();
    dropZone.ondragleave();
    if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
    }
};

videoInput.onchange = () => {
    if (videoInput.files.length > 0) {
        handleFileSelection(videoInput.files[0]);
    }
};

function handleFileSelection(file) {
    if (!file.type.startsWith('video/')) {
        alert("Please select a valid video file.");
        return;
    }
    selectedFile = file;
    dropZone.querySelector('h3').textContent = file.name;
    dropZone.querySelector('p').textContent = "File selected and ready to process";
}

processBtn.onclick = async () => {
    if (!selectedFile) {
        alert("Please select a video file first.");
        return;
    }

    const formData = new FormData();
    formData.append('video', selectedFile);

    // Initial UI state
    processBtn.style.display = 'none';
    progressContainer.style.display = 'block';
    statusText.textContent = "Uploading video...";
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            statusText.textContent = "Detection in progress...";
            pollProgress(data.task_id, data.result_url);
        } else {
            alert("Error: " + data.error);
            resetUI();
        }
    } catch (error) {
        alert("Upload failed: " + error.message);
        resetUI();
    }
};

function pollProgress(taskId, resultUrl) {
    const interval = setInterval(async () => {
        try {
            const response = await fetch(`/progress/${taskId}`);
            const data = await response.json();
            
            progressFill.style.width = data.progress + "%";
            
            if (data.progress < 50) {
                statusText.textContent = `Analyzing frames: ${data.progress}%`;
            } else if (data.progress < 100) {
                statusText.textContent = `Generating annotated video: ${data.progress}%`;
            } else {
                statusText.textContent = "Finalizing...";
            }

            // We check for completion by seeing if the result is ready 
            // In this sync version, the /upload call actually waits, 
            // but we poll just in case we change to async later.
        } catch (e) {
            console.error(e);
        }
    }, 1000);

    // Since our current backend is sync, we can just show the result 
    // when the upload fetch returns. I'll modify main.js to handle this.
    showResult(resultUrl, interval);
}

function showResult(url, interval) {
    if (interval) clearInterval(interval);
    progressFill.style.width = "100%";
    statusText.textContent = "Processing complete!";
    
    setTimeout(() => {
        uploadCard.style.display = 'none';
        resultContainer.style.display = 'block';
        videoResult.src = url;
    }, 1000);
}

function resetUI() {
    processBtn.style.display = 'inline-block';
    progressContainer.style.display = 'none';
    progressFill.style.width = "0%";
}
