from django.shortcuts import render, redirect
from django.contrib import messages
from .models import UserProfile
import os
import pandas as pd
import joblib
from django.conf import settings


def index(request):
    return render(request, 'index.html')


def user_login(request):
    if request.method == 'POST':
        username = request.POST['username']
        password = request.POST['password']
        try:
            user = UserProfile.objects.get(username=username, password=password)
            if not user.is_active:
                messages.error(request, 'Status not activated')
                return redirect('user_login')
            request.session['username'] = username
            return redirect('predict')
        except UserProfile.DoesNotExist:
            messages.error(request, 'Invalid details')
            return redirect('user_login')
    return render(request, 'userlogin.html')


def user_register(request):
    if request.method == 'POST':
        try:
            UserProfile.objects.create(
                name=request.POST['name'],
                username=request.POST['username'],
                email=request.POST['email'],
                mobile=request.POST['mobile'],
                password=request.POST['password'],
                locality=request.POST['locality'],
                state=request.POST['state'],
                is_active=False
            )
            messages.success(request, 'Registration successful! Await admin activation.')
        except:
            messages.error(request, 'Username or email already exists')

        return redirect('user_register')

    return render(request, 'userregister.html')


def admin_login(request):
    if request.method == 'POST':
        if request.POST['username'] == 'admin' and request.POST['password'] == 'admin':
            request.session['admin'] = True
            return redirect('admin_home')
        messages.error(request, 'Invalid admin credentials')
    return render(request, 'adminlogin.html')


def admin_home(request):
    if not request.session.get('admin'):
        return redirect('admin_login')
    return render(request, 'adminhome.html')


def user_details(request):
    if not request.session.get('admin'):
        return redirect('admin_login')
    users = UserProfile.objects.all()
    return render(request, 'userdetails.html', {'users': users})


def activate_user(request, user_id):
    if not request.session.get('admin'):
        return redirect('admin_login')

    user = UserProfile.objects.get(id=user_id)
    user.is_active = True
    user.save()

    messages.success(request, f'User {user.username} activated')
    return redirect('user_details')


def logout_view(request):
    request.session.flush()
    return redirect('index')


# ✅ FIXED PREDICT FUNCTION (no warning)
def predict(request):
    if not request.session.get('username'):
        return redirect('user_login')

    if request.method == 'POST':
        model = joblib.load(os.path.join(settings.BASE_DIR, 'data', 'random_forest_model (1).pkl'))
        scaler = joblib.load(os.path.join(settings.BASE_DIR, 'data', 'scaler.pkl'))

        features = [
            'loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i', 'e', 'b', 't',
            'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment',
            'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd', 'branchCount'
        ]

        try:
            form_data = request.POST.dict()
            values = [float(form_data[f]) for f in features]

            # ✅ FIX: use DataFrame
            X = pd.DataFrame([values], columns=features)

            X_scaled = scaler.transform(X)
            y_pred = model.predict(X_scaled)

            result = 'Defective' if y_pred[0] == 1 else 'Non-Defective'

            return render(request, 'index1.html', {
                'username': request.session['username'],
                'prediction': result
            })

        except Exception as e:
            messages.error(request, f'Error: {str(e)}')

    return render(request, 'index1.html', {
        'username': request.session.get('username')
    })


# ✅ THIS WAS YOUR ERROR → NOW FIXED
def about_us(request):
    return render(request, 'aboutus.html')