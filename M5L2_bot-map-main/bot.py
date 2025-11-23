import telebot
from config import *
from logic import *

bot = telebot.TeleBot(TOKEN)

@bot.message_handler(commands=['start'])
def handle_start(message):
    bot.send_message(message.chat.id, "Привет! Я бот, который может показывать города на карте. Напиши /help для списка команд.")

@bot.message_handler(commands=['help'])
def handle_help(message):
    bot.send_message(message.chat.id, "Доступные команды:/start - запуск бота\n"
    "/help - помощь\n"
    "/show_city название - показать один город на карте\n"
    "/remember_city название - сохранить город\n"
    "/show_my_cities - показать все сохранённые города\n")


@bot.message_handler(commands=['show_city'])
def handle_show_city(message):
    city_name = message.text.split()[-1]
    # Реализуй отрисовку города по запросу
    coords = manager.get_coordinates(city_name)
    lat, lon = coords
    fig = plt.figure(figsize=(9, 5))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.stock_img()
    ax.coastlines()
    ax.plot(lon, lat, 'ro', markersize=6, transform=ccrs.Geodetic())
    ax.text(lon + 1, lat + 1, city_name, fontsize=10, transform=ccrs.Geodetic())
    img_path = f"{city_name}_map.png"
    plt.savefig(img_path)
    plt.close()

@bot.message_handler(commands=['remember_city'])
def handle_remember_city(message):
    user_id = message.chat.id
    city_name = message.text.split()[-1]
    if manager.add_city(user_id, city_name):
        bot.send_message(message.chat.id, f'Город {city_name} успешно сохранен!')
    else:
        bot.send_message(message.chat.id, 'Такого города я не знаю. Убедись, что он написан на английском!')

@bot.message_handler(commands=['show_my_cities'])
def handle_show_visited_cities(message):
    cities = manager.select_cities(message.chat.id)
    # Реализуй отрисовку всех городов
    file = "my_cities.png"
    manager.create_grapf(file, cities)
    bot.send_photo(message.chat.id, open(file, "rb"))


if __name__=="__main__":
    manager = DB_Map(DATABASE)
    bot.polling()
