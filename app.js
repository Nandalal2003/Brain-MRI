class NeuroVisionAI {
    constructor() {
        this.currentModality = 'neuro';
        this.analysisHistory = [];
        this.isAnalyzing = false;
        this.apiBaseUrl = 'http://localhost:5000';
        this.currentResults  = null;   // stores latest result for report
        this.currentImageUrl = null;   // stores latest image blob URL
        this.init();
    }
    
    init() {
        this.setupEventListeners();
        this.setCurrentDate();
        console.log('NeuroVision+ Brain MRI AI System Initialized');
        console.log('API Base URL:', this.apiBaseUrl);
    }
    
    setupEventListeners() {
        // File upload
        const fileInput = document.getElementById('fileInput');
        if (fileInput) {
            fileInput.addEventListener('change', (e) => {
                console.log('File input changed');
                if (e.target.files && e.target.files[0]) {
                    console.log('File selected:', e.target.files[0].name);
                    this.handleImageUpload(e.target.files[0]);
                }
            });
        }
        
        // Drag and drop
        const uploadArea = document.getElementById('uploadArea');
        if (uploadArea) {
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.classList.add('dragover');
            });
            
            uploadArea.addEventListener('dragleave', () => {
                uploadArea.classList.remove('dragover');
            });
            
            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.classList.remove('dragover');
                console.log('File dropped');
                if (e.dataTransfer.files.length > 0) {
                    console.log('Dropped file:', e.dataTransfer.files[0].name);
                    this.handleImageUpload(e.dataTransfer.files[0]);
                }
            });
        }
    }
    
    selectModality(modality) {
        this.currentModality = 'neuro';
    }
    
    handleImageUpload(file) {
        console.log('handleImageUpload called with file:', file);
        
        if (!file) {
            console.error('No file provided');
            this.showNotification('No file provided', 'error');
            return;
        }
        
        if (!file.type.startsWith('image/')) {
            console.error('Invalid file type:', file.type);
            this.showNotification('Please select a valid image file', 'error');
            return;
        }
        
        console.log('File is valid, starting analysis...');
        this.startRealAnalysis(file);
    }
    
    async startRealAnalysis(file) {
        console.log('startRealAnalysis called');
        
        if (this.isAnalyzing) {
            console.warn('Analysis already in progress');
            this.showNotification('Analysis already in progress', 'error');
            return;
        }
        
        this.isAnalyzing = true;
        this.showLoading();
        
        // Simulate processing steps
        let step = 1;
        const processInterval = setInterval(() => {
            document.querySelectorAll('.processing-step').forEach((s, i) => {
                s.classList.toggle('active', i < step);
            });
            step++;
            
            if (step > 4) {
                clearInterval(processInterval);
            }
        }, 800);
        
        try {
            await new Promise(resolve => setTimeout(resolve, 15000)); 
            console.log('Creating FormData...');
            const formData = new FormData();
            formData.append('image', file);
            
            console.log('Calling API:', `${this.apiBaseUrl}/api/analyze`);
            
            const response = await fetch(`${this.apiBaseUrl}/api/analyze`, {
                method: 'POST',
                body: formData
            });
            
            console.log('Response status:', response.status);
            
            const results = await response.json();
            console.log('Analysis results:', results);
            
            // Check if there's an error in the response
            if (results.error) {
                clearInterval(processInterval);
                this.isAnalyzing = false;
                document.getElementById('loading').classList.add('hidden');
                this.showErrorBlock(results);
                return;
            }
            
            // Create image URL for display
            const imageUrl = URL.createObjectURL(file);
            
            // Show results with real data
            this.showResults(results, imageUrl);
            
            this.showNotification('Analysis completed successfully!', 'success');
            
        } catch (error) {
            console.error('Analysis error:', error);
            this.showNotification(`Analysis failed: ${error.message}`, 'error');
            document.getElementById('loading').classList.add('hidden');
        } finally {
            clearInterval(processInterval);
            this.isAnalyzing = false;
        }
    }
    
    showErrorBlock(errorData) {
        console.log('Showing error block');
        
        // Hide loading and results sections
        document.getElementById('loading').classList.add('hidden');
        document.getElementById('results').classList.add('hidden');
        
        // Create or get error section
        let errorSection = document.getElementById('errorSection');
        if (!errorSection) {
            errorSection = document.createElement('section');
            errorSection.id = 'errorSection';
            errorSection.className = 'results-section';
            document.querySelector('main') ? 
                document.querySelector('main').appendChild(errorSection) : 
                document.body.appendChild(errorSection);
        }
        
        // Clear previous error content
        errorSection.innerHTML = '';
        
        // Create error content
        const errorHTML = `
            <div class="container">
                <div class="error-container" style="max-width: 800px; margin: 0 auto; padding: 3rem; background: var(--card-bg); border-radius: 20px; border: 2px solid #ef4444;">
                    <div style="text-align: center; margin-bottom: 2rem;">
                        <div style="width: 100px; height: 100px; margin: 0 auto 1.5rem; background: rgba(239, 68, 68, 0.2); border-radius: 50%; display: flex; align-items: center; justify-content: center;">
                            <i class="fas fa-exclamation-triangle" style="font-size: 3rem; color: #ef4444;"></i>
                        </div>
                        <h2 style="font-size: 2rem; font-weight: 700; margin-bottom: 1rem; color: #ef4444;">Invalid Image Detected </h2>
                        <p style="font-size: 1.1rem; color: #9ca3af; line-height: 1.6;">
                            ${errorData.message}
                        </p>
                    </div>
                    
           
                    

                    
                    <div style="text-align: center; margin-top: 2.5rem;">
                        <button class="btn btn-primary" onclick="window.neuroAI.resetUpload()" style="display: inline-flex; align-items: center; gap: 0.75rem;">
                            <i class="fas fa-redo"></i>
                            Try Again with Valid Image
                        </button>
                    </div>
                </div>
            </div>
        `;
        
        errorSection.innerHTML = errorHTML;
        errorSection.classList.remove('hidden');
        
        // Scroll to error section
        setTimeout(() => {
            errorSection.scrollIntoView({ behavior: 'smooth' });
        }, 100);
        
        // Show error notification
        this.showNotification(errorData.message, 'error');
    }
    
    resetUpload() {
        console.log('Resetting upload');
        
        // Hide error section
        const errorSection = document.getElementById('errorSection');
        if (errorSection) {
            errorSection.classList.add('hidden');
        }
        
        // Reset file input
        const fileInput = document.getElementById('fileInput');
        if (fileInput) {
            fileInput.value = '';
        }
        
        // Scroll to upload section
        scrollToSection('upload');
    }
    
    showLoading() {
        console.log('Showing loading screen');
        
        // Hide error section if it exists
        const errorSection = document.getElementById('errorSection');
        if (errorSection) {
            errorSection.classList.add('hidden');
        }
        
        document.getElementById('loading').classList.remove('hidden');
        document.getElementById('results').classList.add('hidden');
        
        const loadingTitle = document.getElementById('loadingTitle');
        const loadingDesc = document.getElementById('loadingDesc');
        
        loadingTitle.textContent = 'Analyzing Brain MRI';
        loadingDesc.textContent = 'CNN is processing brain structures with Grad-CAM visualization...';
        document.getElementById('loading').classList.add('neuro-loading');
        document.getElementById('loading').classList.remove('chest-loading');
    }
    
    showResults(results, imageUrl) {
        console.log('Showing results');
        this.currentResults  = results;
        this.currentImageUrl = imageUrl;
        
        // Hide error section if it exists
        const errorSection = document.getElementById('errorSection');
        if (errorSection) {
            errorSection.classList.add('hidden');
        }
        
        document.getElementById('loading').classList.add('hidden');
        document.getElementById('results').classList.remove('hidden');
        
        // Update report metadata
        document.getElementById('reportDate').textContent = new Date().toLocaleDateString();
        document.getElementById('analysisTime').textContent = new Date().toLocaleTimeString();
        
        // Set diagnosis (REAL from CNN)
        document.getElementById('conditionText').textContent = results.condition;
        document.getElementById('confidenceValue').textContent = `${(results.confidence * 100).toFixed(1)}%`;
        
        // Set severity (simulated)
        const severityIndicator = document.getElementById('severityIndicator');
        severityIndicator.textContent = results.severity;
        severityIndicator.className = `severity-indicator severity-${results.severity.toLowerCase()}`;
        
        // Set modality class for styling
        document.getElementById('diagnosisCard').className = 
            `diagnosis-card animate-in neuro-diagnosis`;
        
        // Render confidence bars (REAL from CNN)
        this.renderConfidenceBars(results.all_confidences, results.condition);
        
        // Render findings (simulated)
        this.renderFindings(results.findings);
        
        // Render recommendations (simulated)
        this.renderRecommendations(results.recommendations);
        
        // Load original image
        const originalImg = document.getElementById('originalImage');
        originalImg.src = imageUrl;
        
        // Load REAL Grad-CAM heatmap
        if (results.heatmap_base64) {
            console.log('Displaying Grad-CAM heatmap');
            this.displayGradCAMHeatmap(results.heatmap_base64);
        } else {
            console.log('No Grad-CAM heatmap, using fallback');
            originalImg.onload = () => {
                this.generateMedicalHeatmap(results.heatmap_data, results.condition);
            };
        }
        
        // Add to history
        this.analysisHistory.push({
            ...results,
            imageUrl,
            timestamp: new Date().toISOString()
        });
        
        // Scroll to results
        setTimeout(() => {
            document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
        }, 100);
    }
    
    displayGradCAMHeatmap(heatmapBase64) {
        console.log('displayGradCAMHeatmap called');
        const canvas = document.getElementById('heatmapCanvas');
        const ctx = canvas.getContext('2d');
        
        // Create image from base64
        const img = new Image();
        img.onload = () => {
            console.log('Grad-CAM image loaded');
            // Clear canvas
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            
            // Draw heatmap
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
            
            // Add overlay label
            ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
            ctx.font = 'italic 14px Arial';
            ctx.textAlign = 'right';
            ctx.fillText('Brain MRI Grad-CAM Analysis', 
                        canvas.width - 20, canvas.height - 20);
        };
        img.onerror = () => {
            console.error('Failed to load Grad-CAM image');
        };
        img.src = `data:image/png;base64,${heatmapBase64}`;
    }
    
    renderConfidenceBars(confidences, predictedCondition) {
        console.log('Rendering confidence bars');
        const container = document.getElementById('confidenceBars');
        container.innerHTML = '';
        
        Object.entries(confidences)
            .sort((a, b) => b[1] - a[1])
            .forEach(([condition, confidence]) => {
                const bar = document.createElement('div');
                bar.className = 'confidence-bar';
                
                const percentage = (confidence * 100).toFixed(1);
                
                // Generate gradient based on confidence
                let gradient;
                if (confidence > 0.7) {
                    gradient = 'linear-gradient(90deg, #22c55e, #3b82f6)';
                } else if (confidence > 0.4) {
                    gradient = 'linear-gradient(90deg, #f59e0b, #eab308)';
                } else {
                    gradient = 'linear-gradient(90deg, #6b7280, #9ca3af)';
                }
                
                bar.innerHTML = `
                    <div class="bar-header">
                        <span class="bar-label">${condition}</span>
                        <span class="bar-percentage">${percentage}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: ${percentage}%; background: ${gradient};"></div>
                    </div>
                `;
                
                container.appendChild(bar);
            });
    }
    
    renderFindings(findings) {
        console.log('Rendering findings');
        const container = document.getElementById('findingsGrid');
        container.innerHTML = '';
        
        findings.forEach(finding => {
            const card = document.createElement('div');
            card.className = `finding-card neuro`;
            
            // Convert string findings to object format
            let title, desc;
            if (typeof finding === 'string') {
                title = finding.split(':')[0] || finding.substring(0, 30);
                desc = finding;
            } else {
                title = finding.title;
                desc = finding.desc;
            }
            
            card.innerHTML = `
                <div class="finding-title">
                    <i class="fas fa-search-plus"></i>
                    ${title}
                </div>
                <div class="finding-desc">${desc}</div>
            `;
            container.appendChild(card);
        });
    }
    
    renderRecommendations(recommendations) {
        console.log('Rendering recommendations');
        const container = document.getElementById('recommendationsGrid');
        container.innerHTML = '';
        
        recommendations.forEach(rec => {
            const item = document.createElement('div');
            item.className = 'recommendation-item';
            item.innerHTML = `
                <div class="rec-icon">
                    <i class="${rec.icon}"></i>
                </div>
                <div class="rec-content">
                    <h5>${rec.title}</h5>
                    <p>${rec.desc}</p>
                </div>
            `;
            container.appendChild(item);
        });
    }
    
    generateMedicalHeatmap(heatmapData, condition) {
        console.log('Generating fallback heatmap');
        const canvas = document.getElementById('heatmapCanvas');
        const ctx = canvas.getContext('2d');
        const originalImg = document.getElementById('originalImage');
        
        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        // Draw the original image
        ctx.drawImage(originalImg, 0, 0, canvas.width, canvas.height);
        
        if (!heatmapData || !heatmapData.hotspots || heatmapData.hotspots.length === 0) {
            console.warn('No heatmap data available');
            return;
        }
        
        // Create heatmap overlay
        ctx.globalCompositeOperation = 'screen';
        
        heatmapData.hotspots.forEach(([x, y], index) => {
            const intensity = heatmapData.intensities[index];
            this.drawHeatmapSpot(ctx, x, y, intensity);
        });
        
        ctx.globalCompositeOperation = 'source-over';
        
        // Add medical annotations
        this.drawMedicalAnnotations(ctx, heatmapData);
    }
    
    drawHeatmapSpot(ctx, x, y, intensity) {
        const size = 30 + (intensity * 70);
        
        // Purple to yellow gradient for neuro
        const r = Math.floor(124 + intensity * 131);
        const g = Math.floor(58 + intensity * 47);
        const b = Math.floor(237 - intensity * 137);
        
        const alpha = 0.3 + (intensity * 0.5);
        
        // Create gradient
        const gradient = ctx.createRadialGradient(x, y, 0, x, y, size);
        gradient.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${alpha})`);
        gradient.addColorStop(0.7, `rgba(${r}, ${g}, ${b}, ${alpha * 0.3})`);
        gradient.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
        
        // Draw spot
        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
        
        // Draw border for high-intensity areas
        if (intensity > 0.7) {
            ctx.strokeStyle = `rgba(255, 255, 255, 0.8)`;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(x, y, size, 0, Math.PI * 2);
            ctx.stroke();
        }
    }
    
    drawMedicalAnnotations(ctx, heatmapData) {
        ctx.fillStyle = 'white';
        ctx.font = 'bold 16px Arial';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        
        // Add shadow for better visibility
        ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
        ctx.shadowBlur = 6;
        ctx.shadowOffsetX = 2;
        ctx.shadowOffsetY = 2;
        
        heatmapData.hotspots.forEach(([x, y], index) => {
            const intensity = heatmapData.intensities[index];
            const confidence = (intensity * 100).toFixed(0);
            
            // Draw confidence percentage
            ctx.fillText(`${confidence}%`, x, y - 40);
            
            // Draw small circle at hotspot center
            ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fill();
        });
        
        // Reset shadow
        ctx.shadowColor = 'transparent';
        ctx.shadowBlur = 0;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 0;
        
        // Add modality label
        ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
        ctx.font = 'italic 14px Arial';
        ctx.textAlign = 'right';
        ctx.fillText('Brain MRI Analysis', 
                    canvas.width - 20, canvas.height - 20);
    }
    
    showNotification(message, type = 'info') {
        console.log(`Notification [${type}]:`, message);
        
        // Create notification element
        const notification = document.createElement('div');
        notification.style.cssText = `
            position: fixed;
            top: 100px;
            right: 20px;
            background: ${type === 'error' ? '#ef4444' : '#10b981'};
            color: white;
            padding: 1rem 1.5rem;
            border-radius: 8px;
            z-index: 10000;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
            animation: slideIn 0.3s ease-out;
            max-width: 400px;
        `;
        
        notification.innerHTML = `
            <div style="display: flex; align-items: center; gap: 0.75rem;">
                <i class="fas fa-${type === 'error' ? 'exclamation-circle' : 'check-circle'}"></i>
                <span>${message}</span>
            </div>
        `;
        
        document.body.appendChild(notification);
        
        // Remove after 5 seconds for errors, 3 for success
        const timeout = type === 'error' ? 5000 : 3000;
        setTimeout(() => {
            notification.style.animation = 'slideOut 0.3s ease-in forwards';
            setTimeout(() => {
                if (notification.parentNode) {
                    document.body.removeChild(notification);
                }
            }, 300);
        }, timeout);
        
        // Add animation styles
        if (!document.getElementById('notificationStyles')) {
            const style = document.createElement('style');
            style.id = 'notificationStyles';
            style.textContent = `
                @keyframes slideIn {
                    from { transform: translateX(100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
                @keyframes slideOut {
                    from { transform: translateX(0); opacity: 1; }
                    to { transform: translateX(100%); opacity: 0; }
                }
            `;
            document.head.appendChild(style);
        }
    }
    
    setCurrentDate() {
        const now = new Date();
        const dateElement = document.getElementById('reportDate');
        if (dateElement) {
            dateElement.textContent = now.toLocaleDateString();
        }
    }
    
    generatePDFReport() {
        if (!this.currentResults) {
            this.showNotification('No results yet — please analyse an image first.', 'error');
            return;
        }

        const r   = this.currentResults;
        const canvas      = document.getElementById('heatmapCanvas');
        const heatmapImg  = canvas ? canvas.toDataURL('image/png') : '';
        const originalImg = this.currentImageUrl || '';

        /* ── Confidence rows ── */
        const confRows = Object.entries(r.all_confidences)
            .sort((a, b) => b[1] - a[1])
            .map(([cls, val]) => {
                const pct  = (val * 100).toFixed(1);
                const color = val > 0.7 ? '#22c55e' : val > 0.4 ? '#f59e0b' : '#9ca3af';
                return `<tr>
                    <td style="padding:8px 14px;font-weight:600;color:#1e1b4b;">${cls}</td>
                    <td style="padding:8px 14px;width:55%;">
                        <div style="background:#e5e7eb;border-radius:4px;height:10px;">
                            <div style="background:${color};width:${pct}%;height:100%;border-radius:4px;"></div>
                        </div>
                    </td>
                    <td style="padding:8px 14px;font-weight:700;color:${color};">${pct}%</td>
                </tr>`;
            }).join('');

        /* ── Findings ── */
        const findingsHTML = (r.findings || []).map(f => {
            const title = typeof f === 'string' ? f.split(':')[0] : f.title;
            const desc  = typeof f === 'string' ? f               : f.desc;
            return `<div style="background:#f8fafc;border-left:4px solid #6366f1;
                        border-radius:6px;padding:12px 16px;margin-bottom:10px;">
                        <div style="font-weight:700;color:#1e1b4b;margin-bottom:4px;">
                            &#128269; ${title}</div>
                        <div style="color:#4b5563;font-size:0.92em;">${desc}</div>
                    </div>`;
        }).join('');

        /* ── Recommendations ── */
        const recsHTML = (r.recommendations || []).map(rec => `
            <div style="display:flex;align-items:flex-start;gap:14px;background:#f0fdf4;
                border:1px solid #bbf7d0;border-radius:8px;padding:14px;margin-bottom:10px;">
                <div style="background:#16a34a;color:white;border-radius:50%;
                    width:36px;height:36px;display:flex;align-items:center;
                    justify-content:center;flex-shrink:0;font-size:1.1rem;">&#10003;</div>
                <div>
                    <div style="font-weight:700;color:#14532d;margin-bottom:3px;">${rec.title}</div>
                    <div style="color:#166534;font-size:0.9em;">${rec.desc}</div>
                </div>
            </div>`).join('');

        const sevColor = r.severity === 'High'     ? '#ef4444'
                       : r.severity === 'Moderate' ? '#f59e0b' : '#22c55e';

        const imgSection = (originalImg || heatmapImg) ? `
            <div class="section-title">&#128247; Imaging</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:4px;">
                ${originalImg ? `
                <div style="border:1px solid #e2e8f0;border-radius:10px;overflow:hidden;">
                    <div style="background:#f1f5f9;padding:10px 14px;font-weight:600;
                        font-size:0.85rem;color:#374151;">&#128247; Input MRI Scan</div>
                    <img src="${originalImg}" style="width:100%;display:block;
                        max-height:260px;object-fit:contain;background:#0f172a;">
                </div>` : ''}
                ${heatmapImg ? `
                <div style="border:1px solid #e2e8f0;border-radius:10px;overflow:hidden;">
                    <div style="background:#f1f5f9;padding:10px 14px;font-weight:600;
                        font-size:0.85rem;color:#374151;">&#128293; Grad-CAM Heatmap</div>
                    <img src="${heatmapImg}" style="width:100%;display:block;
                        max-height:260px;object-fit:contain;background:#0f172a;">
                </div>` : ''}
            </div>` : '';

        const reportHTML = `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Brain MRI Report — ${r.analysis_id || 'NVP'}</title>
    <style>
        *   { margin:0; padding:0; box-sizing:border-box; }
        body{ font-family:'Segoe UI',Arial,sans-serif; color:#1f2937; background:#fff; }

        /* Header */
        .page-header{
            background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 50%,#312e81 100%);
            color:white; padding:26px 40px;
            display:flex; justify-content:space-between; align-items:center;
        }
        .logo{ font-size:1.5rem; font-weight:800; letter-spacing:1px; }
        .logo span{ color:#a5b4fc; }
        .report-sub{ font-size:0.82rem; opacity:.7; margin-top:3px; }
        .hdr-right{ text-align:right; font-size:0.82rem; opacity:.85; line-height:1.7; }

        /* Content */
        .content{ padding:30px 40px; }

        /* Section titles */
        .section-title{
            font-size:0.95rem; font-weight:700; color:#1e1b4b;
            border-bottom:2px solid #e0e7ff; padding-bottom:7px;
            margin:26px 0 14px; text-transform:uppercase; letter-spacing:.5px;
        }

        /* Diagnosis banner */
        .dx-banner{
            background:linear-gradient(135deg,#1e1b4b,#312e81);
            color:white; border-radius:12px; padding:22px 30px;
            display:flex; justify-content:space-between; align-items:center;
            margin-bottom:24px;
        }
        .dx-label{ font-size:.8rem; opacity:.7; margin-bottom:3px; }
        .dx-value{ font-size:1.9rem; font-weight:800; }
        .dx-conf-val{ font-size:2.4rem; font-weight:800; color:#86efac; }
        .dx-conf-lbl{ font-size:.78rem; opacity:.7; }
        .sev-badge{
            display:inline-block; padding:3px 13px; border-radius:20px;
            font-size:.78rem; font-weight:700; margin-top:5px;
            background:${sevColor}33; color:${sevColor}; border:1px solid ${sevColor};
        }

        /* Meta grid */
        .meta-grid{
            display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:24px;
        }
        .meta-box{
            background:#f8fafc; border:1px solid #e2e8f0;
            border-radius:8px; padding:11px 14px;
        }
        .meta-lbl{ font-size:.73rem; color:#6b7280; margin-bottom:3px; }
        .meta-val{ font-size:.92rem; font-weight:600; color:#111827; }

        /* Table */
        table{ width:100%; border-collapse:collapse; }
        thead tr{ background:#1e1b4b; color:white; }
        thead th{ padding:9px 14px; text-align:left; font-size:.83rem; }
        tbody tr:nth-child(even){ background:#f8fafc; }

        /* Disclaimer */
        .disclaimer{
            background:#fef2f2; border:1px solid #fecaca;
            border-radius:8px; padding:13px 17px; margin-top:28px;
            font-size:.81rem; color:#7f1d1d; line-height:1.6;
        }
        .disclaimer strong{ display:block; margin-bottom:3px; color:#991b1b; }

        /* Footer */
        .page-footer{
            margin-top:32px; padding:14px 40px;
            background:#f8fafc; border-top:1px solid #e2e8f0;
            display:flex; justify-content:space-between;
            font-size:.76rem; color:#9ca3af;
        }

        @media print {
            body{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }
            @page{ margin:0; size:A4; }
        }
    </style>
</head>
<body>

<!-- ── Header ── -->
<div class="page-header">
    <div>
        <div class="logo">NEURO<span>VISION</span>+</div>
        <div class="report-sub">Brain MRI Diagnostic Report &nbsp;|&nbsp; ${r.analysis_id || 'N/A'}</div>
    </div>
    <div class="hdr-right">
        <div><strong>Date:</strong> ${r.timestamp ? r.timestamp.split(' ')[0] : new Date().toLocaleDateString()}</div>
        <div><strong>Time:</strong> ${r.timestamp ? r.timestamp.split(' ')[1] : new Date().toLocaleTimeString()}</div>
        <div><strong>Model:</strong> ${r.model_used || 'EfficientNetV2S'}</div>
    </div>
</div>

<div class="content">

    <!-- ── Diagnosis Banner ── -->
    <div class="dx-banner">
        <div>
            <div class="dx-label">PRIMARY DIAGNOSIS</div>
            <div class="dx-value">${r.condition}</div>
            <div><span class="sev-badge">${r.severity} Risk</span></div>
        </div>
        <div style="text-align:right;">
            <div class="dx-conf-val">${(r.confidence * 100).toFixed(1)}%</div>
            <div class="dx-conf-lbl">CONFIDENCE SCORE</div>
        </div>
    </div>

    <!-- ── Meta info ── -->
    <div class="meta-grid">
        <div class="meta-box"><div class="meta-lbl">Analysis ID</div>
            <div class="meta-val">${r.analysis_id || '—'}</div></div>
        <div class="meta-box"><div class="meta-lbl">Date</div>
            <div class="meta-val">${r.timestamp ? r.timestamp.split(' ')[0] : '—'}</div></div>
        <div class="meta-box"><div class="meta-lbl">Processing Time</div>
            <div class="meta-val">${r.processing_time || '—'}</div></div>
        <div class="meta-box"><div class="meta-lbl">Modality</div>
            <div class="meta-val">Brain MRI</div></div>
    </div>

    <!-- ── Images ── -->
    ${imgSection}

    <!-- ── Confidence Breakdown ── -->
    <div class="section-title">&#128202; Confidence Breakdown</div>
    <table>
        <thead><tr>
            <th>Condition</th><th>Probability Distribution</th><th>Score</th>
        </tr></thead>
        <tbody>${confRows}</tbody>
    </table>

    <!-- ── Clinical Findings ── -->
    <div class="section-title">&#128269; Clinical Findings</div>
    ${findingsHTML}

    <!-- ── Recommendations ── -->
    <div class="section-title">&#9989; Clinical Recommendations</div>
    ${recsHTML}

    <!-- ── Disclaimer ── -->
    <div class="disclaimer">
        <strong>&#9888;&#65039; Medical Disclaimer</strong>
        This report is generated by an AI-assisted diagnostic tool for research and educational
        purposes only. It must <strong>NOT</strong> be used as the sole basis for clinical decisions.
        All findings must be verified by a qualified healthcare professional.
    </div>

</div>

<!-- ── Footer ── -->
<div class="page-footer">
    <span>NeuroVision+ Brain MRI AI &nbsp;|&nbsp; ${r.model_used || 'EfficientNetV2S'}</span>
    <span>For Research &amp; Educational Purposes Only</span>
    <span>Report ID: ${r.analysis_id || 'N/A'}</span>
</div>

<script>
    // Auto-trigger print dialog so user can Save as PDF
    window.onload = () => setTimeout(() => window.print(), 400);
</script>
</body>
</html>`;

        const win = window.open('', '_blank', 'width=960,height=720');
        if (!win) {
            this.showNotification(
                'Popup blocked — please allow popups for localhost and try again.', 'error'
            );
            return;
        }
        win.document.write(reportHTML);
        win.document.close();
        this.showNotification('Report ready — choose "Save as PDF" in the print dialog!', 'success');
    }
}

// Global utility functions
function scrollToSection(sectionId) {
    const element = document.getElementById(sectionId);
    if (element) {
        element.scrollIntoView({ behavior: 'smooth' });
    }
}

function selectModality(modality) {
    if (window.neuroAI) {
        window.neuroAI.selectModality('neuro');
    }
}

function generatePDFReport() {
    if (window.neuroAI) {
        window.neuroAI.generatePDFReport();
    }
}

// Initialize when page loads
document.addEventListener('DOMContentLoaded', () => {
    console.log('DOM Content Loaded - Initializing NeuroVision AI');
    window.neuroAI = new NeuroVisionAI();
    console.log('NeuroVision AI initialized successfully');
});
