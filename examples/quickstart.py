from vidsearch import VidSearch

vs = VidSearch(index="numpy")
vs.add_path("sample.mp4")
for r in vs.search("a person walking a dog"):
    print(r["time"], r["score"])
