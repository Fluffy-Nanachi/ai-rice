import pygame

pygame.mixer.init()

def play_once(path):
    pygame.mixer.music.load(path)
    pygame.mixer.music.play()

def play_loop(path):
    pygame.mixer.music.load(path)
    pygame.mixer.music.play(-1)

def stop():
    pygame.mixer.music.stop()
