document.addEventListener('DOMContentLoaded', () => {
    // Global variable for tracking Chart.js instances
    let charts = {};

    const loanForm = document.getElementById('loanForm');
    const predictBtn = document.getElementById('predictBtn');
    const resetBtn = document.getElementById('resetBtn');
    const spinner = document.getElementById('spinner');
    const btnText = document.getElementById('btnText');
    
    const resultsSection = document.getElementById('resultsSection');
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictStatus = document.getElementById('verdictStatus');
    const verdictDesc = document.getElementById('verdictDesc');
    const resultModelBadge = document.getElementById('resultModelBadge');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceBar = document.getElementById('confidenceBar');
    const modelNameBadge = document.getElementById('model-name-badge');

    // Tab Switching Logic
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.getAttribute('data-tab');
            switchTab(tabId);
        });
    });

    function switchTab(tabId) {
        // Toggle active classes on buttons
        tabBtns.forEach(b => {
            if (b.getAttribute('data-tab') === tabId) {
                b.classList.add('active');
            } else {
                b.classList.remove('active');
            }
        });
        
        // Toggle hidden content panels
        tabContents.forEach(content => {
            if (content.getAttribute('id') === tabId) {
                content.classList.remove('hidden');
            } else {
                content.classList.add('hidden');
            }
        });
        
        // Initialize charts if switching to the dashboard tab
        if (tabId === 'dashboard-tab') {
            try {
                initCharts();
            } catch (err) {
                console.error("Error drawing charts:", err);
            }
        }
    }

    // Call-to-action buttons navigation logic
    const startBtns = document.querySelectorAll('.start-predictor-btn');
    startBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-target');
            switchTab(targetTab);
        });
    });

    // Initialize charts immediately on load since Dashboard is active by default
    try {
        initCharts();
    } catch (err) {
        console.warn("Failed to initialize charts on startup. Script will fallback to predictor-only mode.", err);
    }

    // Fetch system health on load to check if model is ready and update badges
    fetch('http://127.0.0.1:5000/health')
        .then(response => response.json())
        .then(data => {
            if (data.status === 'healthy' && data.model_loaded) {
                modelNameBadge.textContent = data.model_name;
                resultModelBadge.textContent = data.model_name;
            }
        })
        .catch(err => {
            console.log('Model status could not be fetched. Server might be loading.');
        });

    // Retrain Model Button Logic
    const retrainBtn = document.getElementById('retrainBtn');
    const retrainSpinner = document.getElementById('retrainSpinner');
    const retrainText = document.getElementById('retrainText');
    const metricVals = document.querySelectorAll('.metric-val');

    if (retrainBtn) {
        retrainBtn.addEventListener('click', async () => {
            // Setup loading state
            retrainBtn.disabled = true;
            retrainSpinner.classList.add('fa-spin');
            retrainText.textContent = 'Retraining...';

            try {
                const response = await fetch('http://127.0.0.1:5000/retrain', {
                    method: 'POST'
                });
                const result = await response.json();

                if (response.ok && result.status === 'success') {
                    // Update sidebar metrics dynamically
                    const metrics = result.metrics;
                    metricVals[0].textContent = `${(metrics.Accuracy * 100).toFixed(1)}%`;
                    metricVals[1].textContent = `${(metrics.Precision * 100).toFixed(1)}%`;
                    metricVals[2].textContent = `${(metrics.Recall * 100).toFixed(1)}%`;
                    
                    const f1 = metrics['F1 Score'] || metrics['F1Score'] || metrics['F1'];
                    metricVals[3].textContent = `${(f1 * 100).toFixed(1)}%`;
                    
                    modelNameBadge.textContent = result.model_name;
                    resultModelBadge.textContent = result.model_name;
                    
                    alert(`Model retrained successfully!\nSelected best model: ${result.model_name}\nUpdated F1 Score: ${(f1 * 100).toFixed(2)}%`);
                } else {
                    alert(`Error retraining model: ${result.error || 'Server error occurred'}`);
                }
            } catch (error) {
                console.error('Error retraining model:', error);
                alert('Failed to connect to the retraining API. Ensure the Flask server is running.');
            } finally {
                // Restore button state
                retrainBtn.disabled = false;
                retrainSpinner.classList.remove('fa-spin');
                retrainText.textContent = 'Retrain Model';
            }
        });
    }

    if (loanForm) {
        loanForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            // Setup loading state
            predictBtn.disabled = true;
            spinner.style.display = 'inline-block';
            btnText.innerHTML = 'Processing Request...';
            
            // Hide results panel during transition
            resultsSection.classList.add('hidden');
            
            // Assemble payload
            const formData = new FormData(loanForm);
            const payload = {};
            for (const [key, value] of formData.entries()) {
                payload[key] = value;
            }

            try {
                const response = await fetch('http://127.0.0.1:5000/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(payload)
                });

                const result = await response.json();
                
                if (response.ok && result.status === 'success') {
                    displayResults(result);
                } else {
                    alert(`Error: ${result.error || 'Server error occurred'}`);
                }
            } catch (error) {
                console.error('Error fetching prediction:', error);
                alert('Failed to connect to the prediction API. Ensure the Flask server is running at port 5000.');
            } finally {
                // Restore button states
                predictBtn.disabled = false;
                spinner.style.display = 'none';
                btnText.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Analyze Application';
            }
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            // Reset form inputs to default values
            loanForm.reset();
            
            // Hide results section
            resultsSection.classList.add('hidden');
            resultsSection.classList.remove('approved', 'rejected');
            confidenceBar.style.width = '0%';
        });
    }

    function displayResults(data) {
        // Remove old result styling classes
        resultsSection.classList.remove('hidden', 'approved', 'rejected');
        
        // Set styling based on verdict
        if (data.approved) {
            resultsSection.classList.add('approved');
            verdictIcon.innerHTML = '<i class="fa-solid fa-check"></i>';
            verdictStatus.textContent = 'APPROVED';
            verdictDesc.textContent = `The application meets baseline risk thresholds. Underwriting criteria approved.`;
        } else {
            resultsSection.classList.add('rejected');
            verdictIcon.innerHTML = '<i class="fa-solid fa-xmark"></i>';
            verdictStatus.textContent = 'REJECTED';
            verdictDesc.textContent = `High-risk profile detected. Suggest verifying Credit History or lowering the Loan Amount request.`;
        }

        // Set model name in badges
        resultModelBadge.textContent = data.model_name;
        modelNameBadge.textContent = data.model_name;

        // Set confidence score details
        confidenceValue.textContent = `${data.confidence}%`;
        
        // Trigger width animation on progress bar
        setTimeout(() => {
            confidenceBar.style.width = `${data.confidence}%`;
        }, 50);
    }

    function initCharts() {
        // Safety guard: Check if Chart.js is loaded
        if (typeof Chart === 'undefined') {
            console.warn("Chart.js is not loaded yet. Skipping chart rendering.");
            return;
        }

        // Destroy existing instances to prevent redraw bugs
        Object.values(charts).forEach(c => c.destroy());
        charts = {};
        
        const textLight = '#f3f4f6';
        const textSecondary = '#9ca3af';
        const borderGrid = 'rgba(255, 255, 255, 0.05)';
        const fontConfig = { family: 'Outfit', size: 12 };

        const commonBarOptions = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: textLight, font: fontConfig }
                }
            },
            scales: {
                x: {
                    grid: { color: borderGrid },
                    ticks: { color: textSecondary, font: fontConfig }
                },
                y: {
                    grid: { color: borderGrid },
                    ticks: { color: textSecondary, font: fontConfig }
                }
            }
        };

        // Chart 1: Approval Split (Doughnut)
        const ctxSplit = document.getElementById('approvalSplitChart').getContext('2d');
        if (ctxSplit) {
            charts.split = new Chart(ctxSplit, {
                type: 'doughnut',
                data: {
                    labels: ['Approved', 'Rejected'],
                    datasets: [{
                        data: [422, 192],
                        backgroundColor: ['#10b981', '#ef4444'],
                        borderWidth: 1,
                        borderColor: 'rgba(255, 255, 255, 0.1)'
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'right',
                            labels: { color: textLight, font: fontConfig }
                        }
                    }
                }
            });
        }

        // Chart 2: Credit History Impact (Grouped Bar)
        const ctxCredit = document.getElementById('creditHistoryChart').getContext('2d');
        if (ctxCredit) {
            charts.credit = new Chart(ctxCredit, {
                type: 'bar',
                data: {
                    labels: ['Good Credit (1.0)', 'Poor Credit (0.0)'],
                    datasets: [
                        {
                            label: 'Approved',
                            data: [378, 7],
                            backgroundColor: '#10b981',
                            borderRadius: 6
                        },
                        {
                            label: 'Rejected',
                            data: [97, 82],
                            backgroundColor: '#ef4444',
                            borderRadius: 6
                        }
                    ]
                },
                options: commonBarOptions
            });
        }

        // Chart 3: Education Level Split (Grouped Bar)
        const ctxEducation = document.getElementById('educationChart').getContext('2d');
        if (ctxEducation) {
            charts.education = new Chart(ctxEducation, {
                type: 'bar',
                data: {
                    labels: ['Graduate', 'Not Graduate'],
                    datasets: [
                        {
                            label: 'Approved',
                            data: [340, 82],
                            backgroundColor: '#00cec9',
                            borderRadius: 6
                        },
                        {
                            label: 'Rejected',
                            data: [140, 52],
                            backgroundColor: '#a29bfe',
                            borderRadius: 6
                        }
                    ]
                },
                options: commonBarOptions
            });
        }

        // Chart 4: Property Area Share (Pie)
        const ctxProperty = document.getElementById('propertyAreaChart').getContext('2d');
        if (ctxProperty) {
            charts.property = new Chart(ctxProperty, {
                type: 'pie',
                data: {
                    labels: ['Semiurban', 'Urban', 'Rural'],
                    datasets: [{
                        data: [233, 202, 179],
                        backgroundColor: ['#00cec9', '#a29bfe', '#fd79a8'],
                        borderWidth: 1,
                        borderColor: 'rgba(255, 255, 255, 0.1)'
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'right',
                            labels: { color: textLight, font: fontConfig }
                        }
                    }
                }
            });
        }
    }
});
