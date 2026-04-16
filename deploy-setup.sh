#!/bin/bash

# Quick deployment setup script

echo "🚀 Methane Prediction System - Deployment Setup"
echo "================================================"
echo ""

# Generate NEXTAUTH_SECRET
echo "Generating NEXTAUTH_SECRET..."
SECRET=$(openssl rand -base64 32)
echo "Your NEXTAUTH_SECRET: $SECRET"
echo ""

# Show next steps
echo "📋 Next Steps for Deployment:"
echo "================================"
echo ""
echo "1. RAILWAY BACKEND:"
echo "   - Go to railway.app"
echo "   - New Project → GitHub"
echo "   - Select your repo"
echo "   - Config root directory: backend"
echo "   - Add PostgreSQL service"
echo "   - Copy DATABASE_URL from PostgreSQL service"
echo "   - Add environment variables:"
echo "     - DATABASE_URL=<postgresql connection string>"
echo "     - CORS_ORIGINS=https://yoursite.vercel.app"
echo ""
echo "2. VERCEL FRONTEND:"
echo "   - Go to vercel.com"
echo "   - New Project"
echo "   - Select your repo"
echo "   - Root Directory: frontend"
echo "   - Add environment variables:"
echo "     - NEXT_PUBLIC_API_URL=https://your-api.railway.app"
echo "     - NEXTAUTH_SECRET=$SECRET"
echo "     - DATABASE_URL=<postgresql connection string>"
echo "     - NEXTAUTH_URL=https://yoursite.vercel.app"
echo ""
echo "3. Verify deployment:"
echo "   https://your-api.railway.app/docs (Backend API docs)"
echo "   https://yoursite.vercel.app (Frontend)"
echo ""
echo "✅ Done! Your site will be live once deployed."