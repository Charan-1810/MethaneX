# 🚀 Complete Deployment Instructions - Railway & Vercel

## ✅ Pre-Deployment Checklist (Already Done)
- ✅ Code pushed to GitHub (test branch)
- ✅ Backend FastAPI configured
- ✅ Frontend Next.js configured  
- ✅ Prisma schema updated to PostgreSQL
- ✅ Environment files created
- ✅ Docker configuration ready
- ✅ Git repository initialized

---

## STEP 1: Create PostgreSQL Database on Railway (5 min)

### 1.1 Go to Railway
```
1. Open https://railway.app
2. Click "Login with GitHub"
3. Authorize Railway access
```

### 1.2 Create PostgreSQL
```
1. Once logged in, click "Start a New Project"
2. Select "Provision PostgreSQL"
3. Wait ~30 seconds for database to be created
4. Click on the PostgreSQL icon/service
```

### 1.3 Get Database URL
```
1. Go to the "Connect" tab
2. Look for "Connection String" or "DATABASE_URL"
3. Copy the entire URL (looks like: postgresql://user:pass@host:port/db)
4. **SAVE THIS - You'll need it next!**
```

**Screenshot Path:** PostgreSQL service → Connect tab → Copy DATABASE_URL

---

## STEP 2: Deploy Backend to Railway (10 min)

### 2.1 Create Backend Service
```
1. Go back to Railway Dashboard
2. Click "+ New Service"
3. Select "GitHub Repo"
4. Select your repository: methane-prediction-app
5. Click "Deploy"
```

### 2.2 Configure Environment Variables
```
1. While waiting for initial deploy, click on the "backend" service
2. Go to "Variables" tab
3. Click "Add Variable" for each:

   DATABASE_URL = [PASTE from Step 1.3]
   ALLOWED_ORIGINS = https://your-frontend.vercel.app
   ENVIRONMENT = production
   DEBUG = false

4. Click "Save"
```

### 2.3 Configure Runtime
```
1. Go to "Settings" tab
2. Look for "Root Directory" or "Dockerfile"
3. Set Root Directory to: /backend
   (or leave empty if using root-level Dockerfile)
4. Save
```

### 2.4 Wait for Deployment
```
1. Go to "Deployments" tab
2. Wait until status shows "✅ Deployed"
3. Once deployed, click on the service
4. Look for "Public URL" (e.g., https://methane-api-*.up.railway.app)
5. **SAVE THIS URL - You'll need it for frontend!**
```

### 2.5 Test Backend
```
1. Copy the Public URL from step 2.4
2. Open: https://your-railway-url/docs
3. Should see FastAPI Swagger documentation
4. Try a test prediction endpoint
```

---

## STEP 3: Generate NextAuth Secret (2 min)

### 3.1 Generate Secret Key
```bash
# Run this in your terminal:
openssl rand -base64 32

# You'll get output like:
# aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890+/==

# **SAVE THIS - You'll need it for Vercel!**
```

---

## STEP 4: Deploy Frontend to Vercel (10 min)

### 4.1 Go to Vercel
```
1. Open https://vercel.com
2. Click "Sign In" → "Login with GitHub"
3. Authorize Vercel access
```

### 4.2 Import Project
```
1. Once logged in, click "Add New..." (button at top)
2. Select "Project"
3. Find and select: methane-prediction-app
4. Click "Import"
```

### 4.3 Configure Project
```
1. **Framework Preset:** Should auto-detect "Next.js" ✅
2. **Root Directory:** Set to "frontend"
3. **Node.js Version:** 20 (should be auto-detected)
```

### 4.4 Add Environment Variables (VERY IMPORTANT!)
```
**BEFORE clicking "Deploy", scroll down and add these:**

1. NEXT_PUBLIC_API_URL = [Paste Railway URL from Step 2.4]
   Example: https://methane-api-abc123.up.railway.app

2. NEXTAUTH_URL = [Your Vercel URL - see below for getting it]
   Example: https://methane-prediction.vercel.app

3. NEXTAUTH_SECRET = [Paste from Step 3.1]
   Example: aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890+/==

4. DATABASE_URL = [Paste from Step 1.3]
   (Same PostgreSQL URL as backend)

Leave empty: GitHub OAuth (optional, add later if needed)
```

### 4.5 Deploy Frontend
```
1. Click "Deploy"
2. Wait for build to complete (~3-5 minutes)
3. Once complete, you'll see your Vercel URL
4. Copy the URL (e.g., https://methane-prediction.vercel.app)
5. **UPDATE Railway backend ALLOWED_ORIGINS with this URL!**
```

---

## STEP 5: Update Backend CORS (2 min)

### 5.1 Update Railway Environment Variables
```
1. Go back to Railway
2. Click on your "backend" service
3. Go to "Variables" tab
4. Edit ALLOWED_ORIGINS:
   ALLOWED_ORIGINS = https://your-vercel-url.vercel.app
   
5. Save and wait for auto-redeploy (~1 minute)
```

---

## STEP 6: Test Your Live Website (5 min)

### 6.1 Test Frontend
```
1. Open your Vercel URL (from Step 4.5)
2. Should see your methane prediction website
3. Try these actions:
   ✓ Click "Predict" page
   ✓ Click "Login" page
   ✓ Enter test data and submit
   ✓ Check if prediction comes from backend
```

### 6.2 Check Backend Logs
```
1. Go to Railway
2. Click on backend service
3. Go to "Logs" tab
4. Should see requests from your Vercel frontend
5. Check for any errors
```

### 6.3 Troubleshooting
```
If prediction fails:
1. Check NEXT_PUBLIC_API_URL in Vercel (should be Railway URL)
2. Check CORS in backend (ALLOWED_ORIGINS should be Vercel URL)
3. Check backend logs for errors
4. Verify DATABASE_URL is correct

If auth fails:
1. Check NEXTAUTH_SECRET is set (check not empty)
2. Check NEXTAUTH_URL matches Vercel URL
3. Clear browser cookies and try again
```

---

## STEP 7: Verify Everything is Working

### Frontend Tests
- [ ] Home page loads
- [ ] Navigation works
- [ ] Can navigate to Predict page
- [ ] Can navigate to Dashboard page
- [ ] Can navigate to Bulk upload page
- [ ] Login page is accessible
- [ ] Registration page is accessible

### Backend Tests  
- [ ] API endpoint responds: https://your-api-url/docs
- [ ] Predictions work from frontend
- [ ] Can upload CSV files
- [ ] No CORS errors in browser console

### Database Tests
- [ ] Data is saved after predictions
- [ ] User registrations save to DB
- [ ] Dashboard shows saved predictions
- [ ] Bulk uploads save to DB

---

## 📋 Environment Variables Summary

### Railway Backend Variables
```
DATABASE_URL=postgresql://...
ENVIRONMENT=production
DEBUG=false
ALLOWED_ORIGINS=https://your-vercel-url.vercel.app
```

### Vercel Frontend Variables
```
NEXT_PUBLIC_API_URL=https://your-railway-api.up.railway.app
NEXTAUTH_URL=https://your-vercel-url.vercel.app
NEXTAUTH_SECRET=<generated-secret-key>
DATABASE_URL=postgresql://... (same as backend)
```

---

## 🎯 Final Checklist

- [ ] PostgreSQL created on Railway
- [ ] Backend deployed to Railway
- [ ] Backend PUBLIC_URL working (/docs visible)
- [ ] NEXTAUTH_SECRET generated
- [ ] Frontend deployed to Vercel
- [ ] Environment variables on Vercel set
- [ ] Frontend URL responding
- [ ] Predictions working end-to-end
- [ ] No errors in logs
- [ ] All pages and features tested

---

## 🚀 You're Done!

Once all checkboxes are checked, your website is **LIVE** and **READY** for users! 🎉

**Your deployed app:**
- Frontend: https://your-vercel-url.vercel.app
- Backend API: https://your-railway-api.up.railway.app
- Database: PostgreSQL on Railway

---

## 📞 Quick Support

| Issue | Solution |
|-------|----------|
| CORS Error | Check ALLOWED_ORIGINS on Railway matches Vercel URL |
| API Not Responding | Check Railway backend logs for errors |
| Auth Not Working | Verify NEXTAUTH_SECRET and NEXTAUTH_URL set |
| Database Connection Failed | Check DATABASE_URL is correct |
| Frontend Won't Load | Check Vercel logs for build errors |

---

## 🔄 Redeploying After Changes

**If you push new code:**
```
1. Push to GitHub (git push origin test)
2. Railway will auto-redeploy backend
3. Vercel will auto-redeploy frontend
4. Takes 2-3 minutes
5. No manual action needed!
```

Done! ✅
