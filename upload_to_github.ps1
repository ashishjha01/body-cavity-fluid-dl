# PowerShell script to help upload to GitHub
# Run this script from the body-cavity-fluid-dl directory

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "GitHub Upload Helper Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Git is installed
try {
    $gitVersion = git --version
    Write-Host "✅ Git is installed: $gitVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Git is not installed!" -ForegroundColor Red
    Write-Host "   Download from: https://git-scm.com/download/win" -ForegroundColor Yellow
    exit 1
}

Write-Host ""
Write-Host "Step 1: Initialize Git repository..." -ForegroundColor Yellow
if (Test-Path ".git") {
    Write-Host "   ⚠️  Git repository already initialized" -ForegroundColor Yellow
} else {
    git init
    Write-Host "   ✅ Git repository initialized" -ForegroundColor Green
}

Write-Host ""
Write-Host "Step 2: Add all files..." -ForegroundColor Yellow
git add .
Write-Host "   ✅ Files added to staging" -ForegroundColor Green

Write-Host ""
Write-Host "Step 3: Create initial commit..." -ForegroundColor Yellow
git commit -m "Initial commit: Deep Learning System for Body Cavity Fluid Cytology - ICMR STS 2024"
Write-Host "   ✅ Initial commit created" -ForegroundColor Green

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Next Steps:" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Go to https://github.com/new" -ForegroundColor White
Write-Host "2. Create a new repository named: body-cavity-fluid-dl" -ForegroundColor White
Write-Host "3. DO NOT initialize with README, .gitignore, or license" -ForegroundColor White
Write-Host "4. After creating, run these commands:" -ForegroundColor White
Write-Host ""
Write-Host "   git remote add origin https://github.com/YOUR_USERNAME/body-cavity-fluid-dl.git" -ForegroundColor Gray
Write-Host "   git branch -M main" -ForegroundColor Gray
Write-Host "   git push -u origin main" -ForegroundColor Gray
Write-Host ""
Write-Host "   (Replace YOUR_USERNAME with your GitHub username)" -ForegroundColor Yellow
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan

