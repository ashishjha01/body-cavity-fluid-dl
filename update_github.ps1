# Quick script to update GitHub with all changes in one commit
# Run this from the body-cavity-fluid-dl directory

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Updating GitHub Repository" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if we're in a git repository
if (-not (Test-Path ".git")) {
    Write-Host "❌ Not a git repository!" -ForegroundColor Red
    Write-Host "   Initializing git repository..." -ForegroundColor Yellow
    git init
    Write-Host "   ✅ Git initialized" -ForegroundColor Green
    Write-Host ""
    Write-Host "⚠️  You need to add remote first:" -ForegroundColor Yellow
    Write-Host "   git remote add origin https://github.com/ashishjha/body-cavity-fluid-dl.git" -ForegroundColor Gray
    exit 1
}

# Check git status
Write-Host "📋 Checking changes..." -ForegroundColor Yellow
git status --short
Write-Host ""

# Add all changes
Write-Host "➕ Adding all changes..." -ForegroundColor Yellow
git add .
Write-Host "   ✅ All files added" -ForegroundColor Green
Write-Host ""

# Commit with message
Write-Host "💾 Committing changes..." -ForegroundColor Yellow
$commitMessage = "Update README with SHC Technology, expected results, and latest information"
git commit -m $commitMessage
Write-Host "   ✅ Changes committed" -ForegroundColor Green
Write-Host ""

# Push to GitHub
Write-Host "🚀 Pushing to GitHub..." -ForegroundColor Yellow
git push origin main
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "✅ SUCCESS! All changes pushed to GitHub!" -ForegroundColor Green
    Write-Host ""
    Write-Host "View your repository:" -ForegroundColor Cyan
    Write-Host "https://github.com/ashishjha/body-cavity-fluid-dl" -ForegroundColor White
} else {
    Write-Host ""
    Write-Host "⚠️  Push failed. Trying alternative branch..." -ForegroundColor Yellow
    git push origin master
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ SUCCESS! Pushed to master branch!" -ForegroundColor Green
    } else {
        Write-Host ""
        Write-Host "❌ Push failed. Possible issues:" -ForegroundColor Red
        Write-Host "   1. Check if remote is set: git remote -v" -ForegroundColor Yellow
        Write-Host "   2. Check branch name: git branch" -ForegroundColor Yellow
        Write-Host "   3. Set upstream: git push -u origin main" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan

