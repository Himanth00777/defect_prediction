from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('user_login/', views.user_login, name='user_login'),
    path('user_register/', views.user_register, name='user_register'),
    path('admin_login/', views.admin_login, name='admin_login'),
    path('admin_home/', views.admin_home, name='admin_home'),
    path('user_details/', views.user_details, name='user_details'),
    path('activate_user/<int:user_id>/', views.activate_user, name='activate_user'),
    path('logout/', views.logout_view, name='logout'),
    path('predict/', views.predict, name='predict'),
    path('about_us/', views.about_us, name='about_us'),
    path('train_model/', views.train_model, name='train_model'),
]
