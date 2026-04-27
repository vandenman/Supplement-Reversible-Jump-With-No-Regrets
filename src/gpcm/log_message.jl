import Dates
function log_message(message)
    print("[")
    print(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))
    print("] ")
    println(message)
end